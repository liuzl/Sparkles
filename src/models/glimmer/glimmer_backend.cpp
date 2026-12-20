/*
 * SparklesBackend & BackendFactory Adapter for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 *
 * Pure C++17 host TU (no CUDA headers) — invokes the SM121 CUDA engine through
 * the coarse-grained C API in glimmer_config.h at most once per scheduler tick.
 */

#include "glimmer_backend.h"
#include "glimmer_config.h"
#include "glimmer_tokenizer.h"
#include "glimmer_vision.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace sparkles {
namespace {

bool parse_u32_strict(const std::string& s, uint32_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (!std::isdigit(c)) return false;
    }
    char* end = nullptr;
    const unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v > 0xFFFFFFFFul) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_glimmer_backend_args(const std::vector<std::string>& args,
                                GlimmerRuntimeOptions& opts,
                                std::string& err) {
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        if (a == "--no-vision") {
            opts.enable_vision = false;
        } else if (a == "--no-tma-prefill") {
            opts.use_tma_prefill = false;
        } else if (a == "--no-lm-head-q2") {
            opts.use_lm_head_q2 = false;
        } else if (a == "--kv-nvfp4") {
            opts.kv_nvfp4 = true;
        } else if (a == "--dflash2-dir" || a == "--draft-model") {
            if (i + 1u >= args.size()) {
                err = "missing path after " + a;
                return false;
            }
            opts.dflash2_dir    = args[++i];
            opts.enable_dflash2 = true;
        } else if (a == "--no-dflash2") {
            opts.enable_dflash2 = false;
            opts.dflash2_dir.clear();
        } else if (a == "--no-suffix") {
            opts.use_suffix = false;
        } else if (a == "--dflash2-draft-len") {
            if (i + 1u >= args.size()) {
                err = "missing integer after " + a;
                return false;
            }
            uint32_t k = 0u;
            if (!parse_u32_strict(args[++i], k) || k > 15u) {
                err = "invalid --dflash2-draft-len (expected integer in 0..15)";
                return false;
            }
            opts.dflash2_draft_len = k;
        } else {
            err = "unknown glimmer backend option: " + a;
            return false;
        }
    }
    return true;
}

class GlimmerBackend final : public SparklesBackend {
public:
    explicit GlimmerBackend(GlimmerEngine* eng) : eng_(eng) {
        const GlimmerModelConfig* cfg = glimmer_engine_config(eng_);
        caps_.model_arch           = "glimmer";
        caps_.default_model_name   = (glimmer_engine_weight_format(eng_) == GLIMMER_WEIGHT_NVFP4)
                                         ? "Muse-Glimmer-1.5-30B-NVFP4"
                                         : "Muse-Glimmer-1.5-30B";
        caps_.max_batch            = glimmer_engine_max_batch(eng_);
        caps_.max_ctx              = glimmer_engine_max_ctx(eng_);
        caps_.vocab_size           = cfg ? cfg->vocab_size : GLIMMER_DEFAULT_VOCAB_SIZE;
        caps_.prefill_chunk_cap    = glimmer_engine_prefill_chunk_cap(eng_);
        caps_.paged_kv             = glimmer_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = GLIMMER_KV_PAGE_TOKENS;
        caps_.kv_pool_pages        = glimmer_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = glimmer_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = (cfg && cfg->num_swa_layers() > 0u);
        if (cfg && !cfg->eos_token_ids.empty()) {
            caps_.eos_token_ids = cfg->eos_token_ids;
        } else {
            caps_.eos_token_ids = {GLIMMER_DEFAULT_EOS_ID, GLIMMER_DEFAULT_EOT_ID};
        }
        const bool has_df2 = glimmer_engine_has_dflash2(eng_);
        caps_.has_speculation      = has_df2;
        caps_.has_block_spec       = has_df2;
        caps_.has_batch_block_spec = glimmer_engine_has_batch_dflash2(eng_);
        caps_.batch_block_spec_cap = glimmer_engine_batch_dflash2_cap(eng_);
        caps_.max_block_spec_emit  = has_df2 ? (glimmer_engine_dflash2_draft_len(eng_) + 1u)
                                             : BatchSpecResult::MAX_EMIT_PER_SLOT;
        caps_.has_suffix_spec      = has_df2 && glimmer_engine_use_suffix(eng_);
        caps_.has_vision           = glimmer_engine_has_vision(eng_);
        caps_.image_token_id       = cfg ? cfg->image_token_id : GLIMMER_DEFAULT_IMAGE_TOKEN_ID;
        caps_.vision_spatial_merge = cfg ? cfg->vision_spatial_merge : 2u;
        caps_.has_prompt_logprobs  = true;
    }

    ~GlimmerBackend() override {
        if (eng_) {
            glimmer_engine_unload_dflash2(eng_);
            glimmer_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return glimmer_engine_gpu_allocated_gb(eng_); }

    std::vector<HealthField> extra_health_fields() const override {
        const GlimmerModelConfig* c = glimmer_engine_config(eng_);
        std::vector<HealthField> fields;
        fields.push_back(HealthField::make_string("weight_format",
            glimmer_weight_format_name(glimmer_engine_weight_format(eng_))));
        fields.push_back(HealthField::make_string("kv_format",
            glimmer_engine_is_kv_nvfp4(eng_) ? "nvfp4_hybrid" : "bf16"));
        fields.push_back(HealthField::make_bool("kv_nvfp4",
            glimmer_engine_is_kv_nvfp4(eng_)));
        fields.push_back(HealthField::make_bool("tma_prefill",
            glimmer_engine_use_tma_prefill(eng_)));
        fields.push_back(HealthField::make_bool("lm_head_q2",
            glimmer_engine_use_lm_head_q2(eng_)));
        fields.push_back(HealthField::make_u64("q2_fallbacks",
            glimmer_engine_q2_fallback_count(eng_)));
        fields.push_back(HealthField::make_bool("dflash2",
            glimmer_engine_has_dflash2(eng_)));
        fields.push_back(HealthField::make_bool("dflash2_nvfp4",
            glimmer_engine_has_dflash2_nvfp4(eng_)));
        fields.push_back(HealthField::make_u64("dflash2_draft_len",
            glimmer_engine_dflash2_draft_len(eng_)));
        fields.push_back(HealthField::make_bool("batch_dflash2",
            glimmer_engine_has_batch_dflash2(eng_)));
        fields.push_back(HealthField::make_u64("batch_dflash2_cap",
            glimmer_engine_batch_dflash2_cap(eng_)));
        fields.push_back(HealthField::make_bool("suffix_spec",
            glimmer_engine_use_suffix(eng_)));
        fields.push_back(HealthField::make_u64("suffix_hits",
            glimmer_engine_suffix_hits(eng_)));
        fields.push_back(HealthField::make_u64("suffix_accepted",
            glimmer_engine_suffix_accepted(eng_)));
        fields.push_back(HealthField::make_u64("full_attn_layers", c ? c->num_full_attn_layers() : 0u));
        fields.push_back(HealthField::make_u64("swa_layers",       c ? c->num_swa_layers() : 0u));
        fields.push_back(HealthField::make_u64("sliding_window",   c ? c->sliding_window : 0u));
        const bool has_vis = glimmer_engine_has_vision(eng_);
        fields.push_back(HealthField::make_bool("vision_enabled",  has_vis));
        fields.push_back(HealthField::make_bool("vision",          has_vis));
        fields.push_back(HealthField::make_string("vision_quant_mode",
            glimmer_engine_vision_quant_mode(eng_)));
        if (has_vis) {
            uint64_t vh = 0ull, vm = 0ull, ve = 0ull;
            size_t   vent = 0u, vbytes = 0u;
            glimmer_engine_vision_cache_stats(eng_, &vh, &vm, &ve, &vent, &vbytes);
            fields.push_back(HealthField::make_double("vision_gpu_gb",
                glimmer_engine_vision_gpu_gb(eng_)));
            fields.push_back(HealthField::make_double("vision_last_encode_ms",
                glimmer_engine_vision_last_encode_ms(eng_)));
            fields.push_back(HealthField::make_u64("vision_cache_hits", vh));
            fields.push_back(HealthField::make_u64("vision_cache_misses", vm));
            fields.push_back(HealthField::make_u64("vision_cache_entries", (uint64_t)vent));
        }
        fields.push_back(HealthField::make_bool("vmm_active",      glimmer_engine_vmm_active(eng_)));
        fields.push_back(HealthField::make_double("vmm_reserved_mb",
            (double)glimmer_engine_vmm_reserved_bytes(eng_) / (1024.0 * 1024.0)));
        fields.push_back(HealthField::make_double("vmm_mapped_mb",
            (double)glimmer_engine_vmm_mapped_bytes(eng_) / (1024.0 * 1024.0)));
        fields.push_back(HealthField::make_u64("lazy_graph_captures",
            glimmer_engine_lazy_graph_captures(eng_)));
        return fields;
    }

    bool warmup_serving_graphs(double* out_warmup_ms) override {
        return glimmer_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }
    uint64_t lazy_graph_captures() const override { return glimmer_engine_lazy_graph_captures(eng_); }
    void sync_stream() override { glimmer_engine_sync_stream(eng_); }

    void reset_session(uint32_t sess) override {
        glimmer_engine_reset_session(eng_, sess);
        glimmer_engine_dflash2_reset_session(eng_, sess);
    }
    uint32_t session_pos(uint32_t sess) const override { return glimmer_engine_session_pos(eng_, sess); }
    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return glimmer_engine_set_session_pages(eng_, sess, pages, num_pages);
    }
    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return glimmer_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    BackendSnapshot alloc_snapshot() override {
        GlimmerStateSnapshot* snap = glimmer_engine_alloc_snapshot(eng_);
        if (snap) {
            (void)glimmer_engine_dflash2_alloc_snapshot_ext(eng_, snap);
        }
        return static_cast<BackendSnapshot>(snap);
    }
    void free_snapshot(BackendSnapshot snap) override {
        GlimmerStateSnapshot* gs = static_cast<GlimmerStateSnapshot*>(snap);
        if (gs) {
            glimmer_engine_dflash2_free_snapshot_ext(eng_, gs);
            glimmer_engine_free_snapshot(gs);
        }
    }
    size_t snapshot_bytes() const override {
        return glimmer_engine_snapshot_bytes(eng_) + glimmer_engine_dflash2_snapshot_bytes(eng_);
    }
    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        GlimmerStateSnapshot* gs = static_cast<GlimmerStateSnapshot*>(snap);
        if (!glimmer_engine_save_snapshot(eng_, sess, gs)) return false;
        return glimmer_engine_dflash2_save_snapshot_ext(eng_, sess, gs);
    }
    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        const GlimmerStateSnapshot* gs = static_cast<const GlimmerStateSnapshot*>(snap);
        if (!glimmer_engine_restore_snapshot(eng_, sess, gs, restored_pos)) return false;
        return glimmer_engine_dflash2_restore_snapshot_ext(eng_, sess, gs, restored_pos);
    }
    bool snapshot_has_block_spec(BackendSnapshot snap) const override {
        return glimmer_engine_snapshot_has_dflash2(static_cast<const GlimmerStateSnapshot*>(snap));
    }

    uint64_t snapshot_fingerprint() const override {
        return glimmer_engine_snapshot_fingerprint(eng_);
    }
    bool serialize_checkpoint(BackendSnapshot snap, const int32_t* pages, uint32_t num_pages,
                              uint32_t token_len, std::vector<uint8_t>& out_payload) override {
        return glimmer_engine_serialize_checkpoint(
            eng_, static_cast<const GlimmerStateSnapshot*>(snap),
            pages, num_pages, token_len, out_payload);
    }
    bool deserialize_checkpoint(const uint8_t* payload, size_t payload_bytes,
                                BackendSnapshot dst_snap, const int32_t* dst_pages,
                                uint32_t num_pages, uint32_t expected_token_len) override {
        return glimmer_engine_deserialize_checkpoint(
            eng_, payload, payload_bytes,
            static_cast<GlimmerStateSnapshot*>(dst_snap),
            dst_pages, num_pages, expected_token_len);
    }

    bool prepare_image(const uint8_t* raw_bytes, size_t len,
                       ImageSpanPayload& out, std::string& err) const override {
        if (!glimmer_engine_has_vision(eng_)) {
            err = "Muse-Glimmer vision encoder is not enabled for this model";
            return false;
        }
        const GlimmerVisionConfig* vcfg = glimmer_engine_vision_config(eng_);
        if (vcfg) {
            return glimmer_vision_prepare_image_bytes(raw_bytes, len, *vcfg, out, err);
        }
        const GlimmerModelConfig* cfg = glimmer_engine_config(eng_);
        if (!cfg) {
            err = "Muse-Glimmer model config is unavailable";
            return false;
        }
        return glimmer_vision_prepare_image_bytes(raw_bytes, len, *cfg, out, err);
    }

    bool prefill_chunk(uint32_t sess, const int32_t* tokens, uint32_t T,
                       bool compute_next_token, const SamplingParams* sampling,
                       int32_t* next_token_out, bool init_spec_slot0) override {
        (void)init_spec_slot0;
        return glimmer_engine_prefill_chunk(eng_, sess, tokens, T, compute_next_token,
                                            sampling, next_token_out);
    }

    bool prefill_chunk_multimodal(uint32_t sess, const int32_t* tokens, uint32_t T,
                                  const ImageSpanPayload* images, uint32_t num_images,
                                  uint32_t prompt_tok_offset, bool compute_next_token,
                                  const SamplingParams* sampling, int32_t* next_token_out,
                                  bool init_spec_slot0) override {
        (void)init_spec_slot0;
        return glimmer_engine_prefill_chunk_multimodal(
            eng_, sess, tokens, T, images, num_images, prompt_tok_offset,
            compute_next_token, sampling, next_token_out);
    }

    bool prefill_chunk_logprobs(uint32_t sess,
                                const int32_t* tokens,
                                uint32_t T,
                                const int32_t* target_next_tokens,
                                float* out_logprobs,
                                bool compute_next_token,
                                const SamplingParams* sampling,
                                int32_t* next_token_out,
                                float* out_next_token_logprob = nullptr) override {
        return glimmer_engine_prefill_chunk_logprobs(
            eng_, sess, tokens, T, target_next_tokens, out_logprobs,
            compute_next_token, sampling, next_token_out, out_next_token_logprob);
    }

    bool decode_batch(uint32_t B, const uint32_t* slot_ids, const int32_t* input_tokens,
                      const SamplingParams* sampling_params, int32_t* next_tokens_out) override {
        return glimmer_engine_decode_slots(eng_, B, slot_ids, input_tokens,
                                           sampling_params, next_tokens_out);
    }

    bool block_spec_slot_valid(uint32_t sess) const override {
        return glimmer_engine_dflash2_slot_valid(eng_, sess);
    }

    bool spec_step_slot0(int32_t cur_tok,
                         uint32_t max_emit,
                         bool allow_mtp,
                         bool allow_block_spec,
                         std::vector<int32_t>& emitted_out,
                         uint64_t* out_drafted,
                         uint64_t* out_accepted,
                         const SamplingParams* sampling) override {
        return spec_step_slot0_ex(cur_tok, max_emit, allow_mtp, allow_block_spec,
                                  emitted_out, out_drafted, out_accepted, sampling, false);
    }

    bool spec_step_slot0_ex(int32_t cur_tok,
                            uint32_t max_emit,
                            bool allow_mtp,
                            bool allow_block_spec,
                            std::vector<int32_t>& emitted_out,
                            uint64_t* out_drafted,
                            uint64_t* out_accepted,
                            const SamplingParams* sampling,
                            bool ignore_eos) override {
        (void)allow_mtp;
        return glimmer_engine_spec_step_slot0(
            eng_, cur_tok, max_emit, allow_block_spec,
            emitted_out, out_drafted, out_accepted, sampling, ignore_eos, nullptr);
    }

    bool spec_step_batch(BatchSpecMode mode,
                         uint32_t B,
                         const uint32_t* slot_ids,
                         const int32_t* input_tokens,
                         const uint32_t* max_emit_per_slot,
                         bool allow_block_spec,
                         BatchSpecResult& result,
                         const SamplingParams* sampling_params) override {
        return spec_step_batch_ex(mode, B, slot_ids, input_tokens, max_emit_per_slot,
                                  allow_block_spec, result, sampling_params, nullptr);
    }

    bool spec_step_batch_ex(BatchSpecMode mode,
                            uint32_t B,
                            const uint32_t* slot_ids,
                            const int32_t* input_tokens,
                            const uint32_t* max_emit_per_slot,
                            bool allow_block_spec,
                            BatchSpecResult& result,
                            const SamplingParams* sampling_params,
                            const uint8_t* ignore_eos_mask) override {
        if (mode != BatchSpecMode::BLOCK_SPEC) return false;
        if (!result.out_tokens_stride8 || !result.out_counts || B == 0u) return false;
        int32_t stack_tmp8[32u * 8u];
        std::vector<int32_t> heap_tmp8;
        int32_t* tmp8 = stack_tmp8;
        if (B > 32u) {
            heap_tmp8.resize((size_t)B * 8u, 0);
            tmp8 = heap_tmp8.data();
        }
        if (!glimmer_engine_spec_step_batch(
                eng_, B, slot_ids, input_tokens, max_emit_per_slot, allow_block_spec,
                tmp8, result.out_counts,
                &result.drafted, &result.accepted, &result.ran_block_verify,
                sampling_params, ignore_eos_mask)) {
            return false;
        }
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t cnt = std::min<uint32_t>(result.out_counts[i], 8u);
            int32_t* dst = result.out_tokens_stride8 + (size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT;
            const int32_t* src = tmp8 + (size_t)i * 8u;
            for (uint32_t k = 0u; k < cnt; ++k) dst[k] = src[k];
        }
        return true;
    }

    void suffix_reset_slot(uint32_t sess) override {
        glimmer_engine_suffix_reset_slot(eng_, sess);
    }
    void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) override {
        glimmer_engine_suffix_observe_slot(eng_, sess, start_pos, tokens, n);
    }
    bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const override {
        return glimmer_engine_suffix_batch_has_match(eng_, B, slot_ids);
    }

private:
    GlimmerEngine*      eng_ = nullptr;
    BackendCapabilities caps_{};
};

class GlimmerBackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "glimmer"; }
    const char* default_model_name() const override { return "Muse-Glimmer-1.5-30B"; }

    bool can_load_model(const std::string& model_path) const override {
        return glimmer_is_model_dir(model_path);
    }

    void print_options_help(FILE* out) const override {
        std::fprintf(out,
            "Muse-Glimmer-1.5-30B backend options (--arch glimmer):\n"
            "  --no-vision            Disable multimodal vision encoder (enabled by default when vision weights exist)\n"
            "  --no-tma-prefill       Disable SM121 2-term NVFP4 Early-TMA prefill (use cuBLAS fallback)\n"
            "  --no-lm-head-q2        Disable exact 2-stage Q2 greedy lm_head screening\n"
            "  --kv-nvfp4             Enable QAD unit-scale NVFP4 KV cache on 13 full NoPE layers\n"
            "  --dflash2-dir <path>   Path to DFlash-2 assistant checkpoint (alias: --draft-model)\n"
            "  --no-dflash2           Disable DFlash-2 speculative decoding (skips sibling auto-discovery)\n"
            "  --no-suffix            Disable hybrid CPU SuffixIndex speculative boost\n"
            "  --dflash2-draft-len K  Max DFlash-2 draft tokens per round (0 = auto 15, max 15)\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args, std::string& err) const override {
        GlimmerRuntimeOptions tmp{};
        return parse_glimmer_backend_args(backend_args, tmp, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& backend_args) const override {
        (void)backend_args;
        return common.model_path;
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(const std::string& tokenizer_dir,
                                                        std::string& err) const override {
        auto tok = std::make_unique<GlimmerTokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "failed to load Muse-Glimmer tokenizer from '" + tokenizer_dir + "'";
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(const CommonLoadOptions& common,
                                                    const std::vector<std::string>& backend_args,
                                                    double* out_load_s,
                                                    std::string& err) const override {
        GlimmerRuntimeOptions opts{};
        opts.max_batch      = common.max_batch;
        opts.max_ctx        = common.max_ctx;
        opts.prefill_chunk  = common.prefill_chunk;
        opts.paged_kv       = common.paged_kv;
        opts.kv_pool_pages  = common.kv_pool_pages;
        opts.use_cuda_graph = common.use_cuda_graph;

        if (!parse_glimmer_backend_args(backend_args, opts, err)) {
            return nullptr;
        }

        GlimmerEngine* eng = glimmer_engine_create(common.model_path.c_str(), &opts, out_load_s);
        if (!eng) {
            err = "glimmer_engine_create failed for '" + common.model_path + "'";
            return nullptr;
        }
        double df2_load_s = 0.0;
        if (!glimmer_engine_load_dflash2(eng, common.model_path.c_str(), &df2_load_s)) {
            err = "glimmer_engine_load_dflash2 failed for '" +
                  (opts.dflash2_dir.empty() ? common.model_path : opts.dflash2_dir) + "'";
            glimmer_engine_unload_dflash2(eng);
            glimmer_engine_free(eng);
            return nullptr;
        }
        if (out_load_s) *out_load_s += df2_load_s;
        return std::make_unique<GlimmerBackend>(eng);
    }
};

} /* anonymous namespace */

std::unique_ptr<BackendFactory> make_glimmer_backend_factory() {
    return std::make_unique<GlimmerBackendFactory>();
}

} /* namespace sparkles */
