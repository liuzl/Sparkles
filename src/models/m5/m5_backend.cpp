/*
 * SparklesBackend & BackendFactory Adapter for Mistral 5 Nano & Mistral 5 Flash.
 *
 * Pure C++17 host TU (no CUDA headers) — invokes the SM121 CUDA engine through
 * the coarse-grained C API in m5_config.h at most once per scheduler tick.
 */

#include "m5_backend.h"
#include "m5_config.h"
#include "m5_mtp.h"
#include "m5_tokenizer.h"
#include "m5_vision.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace sparkles {
namespace {

static uint32_t m5_default_solo_prefill_chunk() {
    uint32_t val = 8192u;
    const char* env = std::getenv("SPARKLES_M5_DEFAULT_PREFILL_CHUNK");
    if (env && *env) {
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(env, &endp, 10);
        if (endp && endp != env && parsed >= 64ul && parsed <= 65536ul) {
            val = static_cast<uint32_t>(parsed);
        }
    }
    return val;
}

bool parse_m5_backend_args(const std::vector<std::string>& args,
                           M5RuntimeOptions& opts,
                           std::string& err) {
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need_val = [&](const char* flag, std::string& out) -> bool {
            if (i + 1u >= args.size()) {
                err = std::string("missing value after ") + flag;
                return false;
            }
            out = args[++i];
            return true;
        };

        if (a == "--kv-fp8") {
            opts.kv_fp8 = 1;
        } else if (a == "--no-kv-fp8" || a == "--kv-bf16") {
            opts.kv_fp8 = 0;
        } else if (a == "--experts-nvfp4") {
            opts.quantize_experts_nvfp4 = true;
        } else if (a == "--no-experts-nvfp4") {
            opts.quantize_experts_nvfp4 = false;
        } else if (a == "--dense-mode") {
            std::string v;
            if (!need_val("--dense-mode", v)) return false;
            if (v == "auto")       opts.dense_mode = M5_DENSE_AUTO;
            else if (v == "bf16")  opts.dense_mode = M5_DENSE_BF16;
            else if (v == "fp8")   opts.dense_mode = M5_DENSE_FP8;
            else if (v == "nvfp4") opts.dense_mode = M5_DENSE_NVFP4;
            else {
                err = "invalid --dense-mode '" + v + "' (expected auto|bf16|fp8|nvfp4)";
                return false;
            }
        } else if (a == "--no-sdsa") {
            opts.disable_sdsa = true;
        } else if (a == "--no-mtp") {
            opts.use_mtp = false;
        } else if (a == "--mtp-depth") {
            std::string v;
            if (!need_val("--mtp-depth", v)) return false;
            const int d = std::atoi(v.c_str());
            if (d < 0 || d > (int)M5_MTP_MAX_DEPTH) {
                err = "--mtp-depth must be in [0..7]";
                return false;
            }
            opts.use_mtp   = (d > 0);
            opts.mtp_depth = (uint32_t)d;
        } else if (a == "--no-mtp-adaptive") {
            opts.mtp_adaptive = false;
        } else if (a == "--no-suffix") {
            opts.use_suffix = false;
        } else if (a == "--no-lm-head-q2") {
            opts.use_lm_head_q2 = false;
        } else if (a == "--lm-head-q2") {
            opts.use_lm_head_q2 = true;
        } else if (a == "--no-vision") {
            opts.enable_vision = false;
        } else if (a == "--vision-fp8") {
            opts.vision_fp8 = true;
        } else {
            err = "unknown m5 backend option: " + a;
            return false;
        }
    }
    return true;
}

class M5Backend final : public SparklesBackend {
public:
    explicit M5Backend(M5Engine* eng) : eng_(eng) {
        const M5ModelConfig* cfg = m5_engine_config(eng_);
        caps_.model_arch = "m5";
        if (cfg && cfg->variant == M5_VARIANT_FLASH) {
            caps_.default_model_name = "Mistral-5-Flash";
        } else if (cfg && cfg->variant == M5_VARIANT_NANO) {
            caps_.default_model_name = "Mistral-5-Nano";
        } else {
            caps_.default_model_name = "Mistral-5";
        }
        caps_.max_batch            = m5_engine_max_batch(eng_);
        caps_.max_ctx              = m5_engine_max_ctx(eng_);
        caps_.vocab_size           = cfg ? cfg->vocab_size : M5_VOCAB_SIZE;
        caps_.prefill_chunk_cap          = m5_engine_prefill_chunk_cap(eng_);
        caps_.default_solo_prefill_chunk = m5_default_solo_prefill_chunk();
        caps_.paged_kv             = m5_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = M5_KV_PAGE_TOKENS;
        caps_.kv_pool_pages        = m5_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = m5_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = true; /* Hybrid GDP recurrent state */
        const int32_t eos_id       = m5_mtp_engine_eos_token_id(eng_);
        caps_.eos_token_ids        = (eos_id >= 0) ? std::vector<int32_t>{eos_id}
                                                   : std::vector<int32_t>{2};

        /* Wave 2 MTP + Suffix speculative decoding */
        const bool has_mtp = m5_engine_has_mtp(eng_);
        caps_.has_speculation      = has_mtp;
        caps_.has_mtp              = has_mtp;
        caps_.has_batch_mtp        = has_mtp;
        caps_.batch_mtp_cap        = has_mtp ? caps_.max_batch : 0u;
        caps_.batch_mtp_depth      = has_mtp ? std::min(m5_engine_mtp_depth(eng_), M5_MTP_BATCH_MAX_DEPTH) : 0u;
        caps_.mtp_adaptive         = has_mtp && m5_engine_mtp_adaptive(eng_);
        caps_.has_suffix_spec      = m5_engine_use_suffix(eng_);
        caps_.max_block_spec_emit  = (has_mtp && caps_.has_suffix_spec) ? M5_SUFFIX_BIGJUMP_MAX_K : 8u;

        /* Wave 3 Pixtral Multimodal Vision */
        caps_.has_vision           = m5_engine_has_vision(eng_);
        caps_.image_token_id       = (cfg && cfg->has_vision_config) ? cfg->image_token_id : 10;
        caps_.vision_spatial_merge = (cfg && cfg->has_vision_config) ? cfg->vision_spatial_merge : 2u;

        /* Production recommended sampling default (applied when min_p is omitted) */
        caps_.default_min_p        = M5_DEFAULT_MIN_P;
        caps_.has_prompt_logprobs  = true;
        caps_.has_vocab_mask       = true;
    }

    ~M5Backend() override {
        if (eng_) {
            m5_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }
    double gpu_allocated_gb() const override { return m5_engine_gpu_allocated_gb(eng_); }

    std::vector<HealthField> extra_health_fields() const override {
        const M5ModelConfig* c = m5_engine_config(eng_);
        std::vector<HealthField> fields;
        fields.push_back(HealthField::make_string("m5_variant", c ? m5_variant_name(c->variant) : "unknown"));
        fields.push_back(HealthField::make_bool("kv_fp8", m5_engine_is_kv_fp8(eng_)));
        fields.push_back(HealthField::make_string("dense_mode", m5_dense_mode_name(m5_engine_dense_mode(eng_))));
        fields.push_back(HealthField::make_bool("sdsa_enabled", m5_engine_has_sdsa(eng_)));
        fields.push_back(HealthField::make_u64("sdsa_topk", c ? c->index_topk : 0u));
        fields.push_back(HealthField::make_string("expert_format", m5_weight_format_name(m5_engine_expert_format(eng_))));
        fields.push_back(HealthField::make_bool("mtp_enabled", m5_engine_has_mtp(eng_)));
        fields.push_back(HealthField::make_u64("mtp_depth", m5_engine_mtp_depth(eng_)));
        uint64_t mtp_hist[8]{};
        m5_engine_mtp_depth_hist(eng_, mtp_hist);
        fields.push_back(HealthField::make_u64("mtp_k5_cycles", mtp_hist[5]));
        fields.push_back(HealthField::make_u64("mtp_k7_cycles", mtp_hist[7]));
        fields.push_back(HealthField::make_bool("vision_enabled", m5_engine_has_vision(eng_)));
        fields.push_back(HealthField::make_bool("vision_fp8", m5_engine_vision_is_fp8(eng_)));
        fields.push_back(HealthField::make_bool("lm_head_q2_enabled", m5_engine_has_lm_head_q2(eng_)));
        fields.push_back(HealthField::make_u64("lm_head_q2_calls", m5_engine_q2_calls(eng_)));
        fields.push_back(HealthField::make_u64("lm_head_q2_fallbacks", m5_engine_q2_fallbacks(eng_)));
        fields.push_back(HealthField::make_u64("lm_head_stoch_calls", m5_engine_stoch_calls(eng_)));
        fields.push_back(HealthField::make_u64("lm_head_stoch_fallbacks", m5_engine_stoch_fallbacks(eng_)));
        fields.push_back(HealthField::make_u64("kv_pool_pages", m5_engine_kv_pool_pages(eng_)));
        fields.push_back(HealthField::make_u64("lazy_graph_captures", m5_engine_lazy_graph_captures(eng_)));
        fields.push_back(HealthField::make_double("default_min_p", (double)caps_.default_min_p));
        const auto& svecs = m5_engine_steering_vectors(eng_);
        if (!svecs.empty()) {
            fields.push_back(HealthField::make_u64("steering_num_layers", svecs[0].num_layers));
            fields.push_back(HealthField::make_u64("steering_hidden_size", svecs[0].hidden_size));
            fields.push_back(HealthField::make_u64("steering_rank", svecs[0].rank));
        }
        return fields;
    }

    bool warmup_serving_graphs(double* out_warmup_ms) override {
        return m5_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }
    uint64_t lazy_graph_captures() const override { return m5_engine_lazy_graph_captures(eng_); }
    void sync_stream() override { m5_engine_sync_stream(eng_); }

    void reset_session(uint32_t sess) override { m5_engine_reset_session(eng_, sess); }
    uint32_t session_pos(uint32_t sess) const override { return m5_engine_session_pos(eng_, sess); }
    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return m5_engine_set_session_pages(eng_, sess, pages, num_pages);
    }
    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return m5_engine_copy_kv_page(eng_, dst_page, src_page);
    }
    size_t trim_kv_vmm(uint32_t max_live_page_plus_one) override {
        return m5_engine_trim_kv_vmm(eng_, max_live_page_plus_one);
    }

    BackendSnapshot alloc_snapshot() override { return m5_engine_alloc_snapshot(eng_); }
    void free_snapshot(BackendSnapshot snap) override {
        m5_engine_free_snapshot(static_cast<M5StateSnapshot*>(snap));
    }
    size_t snapshot_bytes() const override { return m5_engine_snapshot_bytes(eng_); }
    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        if (!m5_engine_ensure_gdp_slot_mapped(eng_, sess)) return false;
        return m5_engine_save_snapshot(eng_, sess, static_cast<M5StateSnapshot*>(snap));
    }
    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        if (!m5_engine_ensure_gdp_slot_mapped(eng_, sess)) return false;
        return m5_engine_restore_snapshot(eng_, sess, static_cast<const M5StateSnapshot*>(snap), restored_pos);
    }
    bool snapshot_has_mtp(BackendSnapshot snap) const override {
        return m5_snapshot_has_mtp(static_cast<const M5StateSnapshot*>(snap));
    }

    uint64_t snapshot_fingerprint() const override { return m5_engine_snapshot_fingerprint(eng_); }
    bool serialize_checkpoint(BackendSnapshot snap, const int32_t* pages, uint32_t num_pages,
                              uint32_t token_len, std::vector<uint8_t>& out_payload) override {
        if (num_pages > 0u && !m5_engine_ensure_kv_pages_mapped_list(eng_, pages, num_pages)) return false;
        return m5_engine_serialize_checkpoint(eng_, static_cast<const M5StateSnapshot*>(snap),
                                              pages, num_pages, token_len, out_payload);
    }
    bool deserialize_checkpoint(const uint8_t* payload, size_t payload_bytes,
                                BackendSnapshot dst_snap, const int32_t* dst_pages,
                                uint32_t num_pages, uint32_t expected_token_len) override {
        if (num_pages > 0u && !m5_engine_ensure_kv_pages_mapped_list(eng_, dst_pages, num_pages)) return false;
        return m5_engine_deserialize_checkpoint(eng_, payload, payload_bytes,
                                                static_cast<M5StateSnapshot*>(dst_snap),
                                                dst_pages, num_pages, expected_token_len);
    }

    bool prepare_image(const uint8_t* raw_bytes, size_t len,
                       ImageSpanPayload& out, std::string& err) const override {
        const M5ModelConfig* cfg = m5_engine_config(eng_);
        if (!cfg || !m5_engine_has_vision(eng_)) {
            err = "Mistral 5 vision tower is not enabled for this model";
            return false;
        }
        return m5_vision_prepare_image_bytes(raw_bytes, len, *cfg, out, err);
    }

    bool prefill_chunk(uint32_t sess, const int32_t* tokens, uint32_t T,
                       bool compute_next_token, const SamplingParams* sampling,
                       int32_t* next_token_out, bool init_spec_slot0) override {
        return m5_engine_prefill_chunk(eng_, sess, tokens, T, compute_next_token,
                                       sampling, next_token_out, init_spec_slot0);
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
        return m5_engine_prefill_chunk_logprobs(
            eng_, sess, tokens, T, target_next_tokens, out_logprobs,
            compute_next_token, sampling, next_token_out, out_next_token_logprob);
    }

    bool prefill_chunk_multimodal(uint32_t sess, const int32_t* tokens, uint32_t T,
                                  const ImageSpanPayload* images, uint32_t num_images,
                                  uint32_t prompt_tok_offset, bool compute_next_token,
                                  const SamplingParams* sampling, int32_t* next_token_out,
                                  bool init_spec_slot0) override {
        return m5_engine_prefill_chunk_multimodal(
            eng_, sess, tokens, T, images, num_images, prompt_tok_offset,
            compute_next_token, sampling, next_token_out, init_spec_slot0);
    }

    bool prefill_ragged_chunks(uint32_t n_items, const RaggedChunkItem* items,
                               int32_t* next_tokens_out) override {
        return m5_engine_prefill_ragged(eng_, n_items, items, next_tokens_out);
    }

    bool decode_batch(uint32_t B, const uint32_t* slot_ids, const int32_t* input_tokens,
                      const SamplingParams* sampling_params, int32_t* next_tokens_out) override {
        return m5_engine_decode_slots(eng_, B, slot_ids, input_tokens, sampling_params, next_tokens_out);
    }

    uint32_t mtp_slot_pos(uint32_t sess) const override { return m5_engine_mtp_slot_pos(eng_, sess); }

    bool spec_step_slot0(int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                         bool allow_block_spec, std::vector<int32_t>& emitted_out,
                         uint64_t* out_drafted, uint64_t* out_accepted,
                         const SamplingParams* sampling) override {
        return spec_step_slot0_ex(cur_tok, max_emit, allow_mtp, allow_block_spec,
                                  emitted_out, out_drafted, out_accepted, sampling, false);
    }

    bool spec_step_slot0_ex(int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                            bool allow_block_spec, std::vector<int32_t>& emitted_out,
                            uint64_t* out_drafted, uint64_t* out_accepted,
                            const SamplingParams* sampling,
                            bool ignore_eos) override {
        (void)allow_block_spec;
        int32_t buf[M5_SUFFIX_BIGJUMP_MAX_K]{};
        uint32_t cnt = 0u;
        const bool ok = m5_engine_spec_step_slot0_ex(
            eng_, cur_tok, std::min(max_emit, M5_SUFFIX_BIGJUMP_MAX_K), allow_mtp,
            buf, &cnt, out_drafted, out_accepted, sampling, ignore_eos);
        if (!ok) return false;
        emitted_out.assign(buf, buf + cnt);
        return true;
    }

    bool spec_step_batch(BatchSpecMode mode, uint32_t B, const uint32_t* slot_ids,
                         const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                         bool allow_block_spec, BatchSpecResult& result,
                         const SamplingParams* sampling_params) override {
        return spec_step_batch_ex(mode, B, slot_ids, input_tokens, max_emit_per_slot,
                                  allow_block_spec, result, sampling_params, nullptr);
    }

    bool spec_step_batch_ex(BatchSpecMode mode, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                            bool allow_block_spec, BatchSpecResult& result,
                            const SamplingParams* sampling_params,
                            const uint8_t* ignore_eos_mask) override {
        (void)mode;
        (void)allow_block_spec;
        if (!result.out_tokens_stride8 || !result.out_counts || B == 0u) return false;
        result.ran_block_verify = false;
        int32_t stack_tmp8[32u * 8u];
        std::vector<int32_t> heap_tmp8;
        int32_t* tmp8 = stack_tmp8;
        if (B > 32u) {
            heap_tmp8.resize((size_t)B * 8u, 0);
            tmp8 = heap_tmp8.data();
        }
        if (!m5_engine_spec_step_batch_ex(
                eng_, B, slot_ids, input_tokens, max_emit_per_slot, result.req_kd,
                tmp8, result.out_counts,
                &result.drafted, &result.accepted, &result.used_kd,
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

    void suffix_reset_slot(uint32_t sess) override { m5_engine_suffix_reset_slot(eng_, sess); }
    void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) override {
        m5_engine_suffix_observe_slot(eng_, sess, start_pos, tokens, n);
    }
    bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const override {
        return m5_engine_suffix_batch_has_match(eng_, B, slot_ids);
    }

    const std::vector<SteeringVectorInfo>& steering_vectors() const override {
        return m5_engine_steering_vectors(eng_);
    }

    void set_slot_steering(uint32_t sess,
                           int32_t vector_id,
                           float proj_scale,
                           float add_scale,
                           bool active,
                           bool prefill_active = false) override {
        m5_engine_set_slot_steering(eng_, sess, vector_id, proj_scale, add_scale,
                                    active, prefill_active);
    }

    bool set_slot_vocab_mask(uint32_t sess, const uint32_t* mask_words, uint32_t num_words) override {
        return m5_engine_set_slot_vocab_mask(eng_, sess, mask_words, num_words);
    }

private:
    M5Engine*           eng_ = nullptr;
    BackendCapabilities caps_{};
};

class M5BackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "m5"; }
    const char* default_model_name() const override { return "Mistral-5"; }
    uint32_t default_solo_prefill_chunk() const override { return m5_default_solo_prefill_chunk(); }

    bool can_load_model(const std::string& model_path) const override {
        return m5_is_model_dir(model_path);
    }

    void print_options_help(FILE* out) const override {
        std::fprintf(out,
            "Mistral 5 (Nano & Flash — NemotronShortcut) backend options (--arch m5):\n"
            "  --kv-fp8               Force Group-32 FP8 KV cache (default: auto from params.json)\n"
            "  --kv-bf16/--no-kv-fp8  Force BF16 KV cache (overrides params.json dsa.fp8_kv_cache)\n"
            "  --dense-mode <mode>    Dense projection precision: auto|nvfp4|fp8|bf16 (auto: nvfp4 R5 on Nano; fp8/bf16 opt-in)\n"
            "  --experts-nvfp4        On-load GPU NVFP4 block-16 quantization of MoE experts\n"
            "  --no-sdsa              Disable SDSA Top-K sparse attention (force dense NoPE MQA)\n"
            "  --mtp-depth <0..7>     MTP speculative draft depth ceiling (default: 7 adaptive for B==1, <=3 for B>=2; 0 disables)\n"
            "  --no-mtp               Disable Wave 2 MTP speculative draft head\n"
            "  --no-mtp-adaptive      Use fixed MTP depth instead of adaptive depth\n"
            "  --no-suffix            Disable CPU SuffixIndex n-gram drafter\n"
            "  --no-lm-head-q2        Disable exact 2-stage Q2 greedy lm_head screening (env SPARKLES_M5_LM_HEAD_Q2=0)\n"
            "  --no-vision            Disable Wave 3 Pixtral vision encoder\n"
            "  --vision-fp8           Run Pixtral vision encoder linear layers in FP8\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args, std::string& err) const override {
        M5RuntimeOptions tmp{};
        return parse_m5_backend_args(backend_args, tmp, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& backend_args) const override {
        (void)backend_args;
        return common.model_path;
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(const std::string& tokenizer_dir,
                                                        std::string& err) const override {
        auto tok = std::make_unique<M5Tokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "failed to load Mistral 5 Tekken/HF tokenizer from '" + tokenizer_dir + "'";
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(const CommonLoadOptions& common,
                                                    const std::vector<std::string>& backend_args,
                                                    double* out_load_s,
                                                    std::string& err) const override {
        M5RuntimeOptions opts{};
        opts.max_batch          = common.max_batch;
        opts.max_ctx            = common.max_ctx;
        opts.prefill_chunk      = common.prefill_chunk;
        opts.paged_kv           = common.paged_kv;
        opts.kv_pool_pages      = common.kv_pool_pages;
        opts.use_cuda_graph     = common.use_cuda_graph;
        opts.mtp_depth          = M5_MTP_MAX_DEPTH;
        opts.steering_vec_paths = common.steering_vec_paths;

        if (!parse_m5_backend_args(backend_args, opts, err)) {
            return nullptr;
        }

        const auto t_load0 = std::chrono::steady_clock::now();
        const bool     want_mtp          = opts.use_mtp;
        const bool     want_q2           = opts.use_lm_head_q2;
        const uint32_t explicit_kv_pages = opts.kv_pool_pages;

        /* Defer MTP & Q2/AffQ4 init and pass minimal placeholder kv_pool_pages=1 to
         * m5_engine_create so m5_engine_finalize_vmm_and_modules() installs demand-paged
         * VmmSlab GDP/KV slabs (with UMA-aware kv_pool_pages cap & isolated pad slots)
         * BEFORE MTP binds eng->gdp_*_states pointers and BEFORE Q2/AffQ4 sizing. */
        opts.use_mtp        = false;
        opts.use_lm_head_q2 = false;
        opts.kv_pool_pages  = 1u;

        M5Engine* eng = m5_engine_create(common.model_path.c_str(), &opts, out_load_s);
        if (!eng) {
            err = "m5_engine_create failed for '" + common.model_path + "'";
            return nullptr;
        }
        if (!m5_engine_finalize_vmm_and_modules(eng, want_mtp, want_q2, explicit_kv_pages)) {
            m5_engine_free(eng);
            err = "m5_engine_finalize_vmm_and_modules failed for '" + common.model_path + "'";
            return nullptr;
        }
        if (out_load_s) {
            *out_load_s = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_load0).count();
        }
        return std::make_unique<M5Backend>(eng);
    }
};

} /* anonymous namespace */

std::unique_ptr<BackendFactory> make_m5_backend_factory() {
    return std::make_unique<M5BackendFactory>();
}

} /* namespace sparkles */
