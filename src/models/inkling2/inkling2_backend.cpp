/*
 * Thin coarse-grained SparklesBackend & BackendFactory adapter for Inkling-2-Mini.
 */

#include "models/inkling2/inkling2_backend.h"
#include "models/inkling2/inkling2_config.h"
#include "models/inkling2/inkling2_tokenizer.h"
#include "models/inkling2/inkling2_vision.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace sparkles {
namespace {

class Inkling2Backend final : public SparklesBackend {
public:
    Inkling2Backend(Inkling2Engine* eng, bool owns_engine)
        : eng_(eng), owns_engine_(owns_engine) {
        caps_.model_arch           = "inkling2";
        caps_.default_model_name   = "Inkling-2-Mini";
        caps_.max_batch            = inkling2_engine_max_batch(eng_);
        caps_.max_ctx              = inkling2_engine_max_ctx(eng_);
        caps_.vocab_size           = INK2_VOCAB_UNPADDED;
        caps_.prefill_chunk_cap    = inkling2_engine_prefill_chunk_cap(eng_);
        caps_.paged_kv             = inkling2_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = INK2_KV_PAGE_TOKENS;
        caps_.kv_pool_pages        = inkling2_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = inkling2_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = true; /* sconv (3.83 MB) + 40-layer sliding KV ring */
        caps_.eos_token_ids        = {INK2_EOS_ID};
        const bool has_dspark      = inkling2_engine_has_dspark(eng_);
        const bool has_suffix      = inkling2_engine_use_suffix(eng_);
        caps_.has_speculation      = has_dspark || has_suffix;
        caps_.has_block_spec       = has_dspark;
        caps_.has_batch_block_spec = (has_dspark || has_suffix) && (caps_.max_batch >= 2u);
        caps_.batch_block_spec_cap = (has_dspark || has_suffix) ? caps_.max_batch : 0u;
        caps_.max_block_spec_emit  = 16u;
        caps_.has_suffix_spec      = has_suffix;
        caps_.has_vision           = inkling2_engine_has_vision(eng_);
        caps_.image_token_id       = Inkling2Tokenizer::IMAGE_PLACEHOLDER_ID;
        caps_.vision_spatial_merge = INK2_VIS_MERGE_SIZE;
        caps_.has_prompt_logprobs  = true;
    }

    ~Inkling2Backend() override {
        if (owns_engine_ && eng_) {
            inkling2_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }

    double gpu_allocated_gb() const override {
        return inkling2_engine_gpu_allocated_gb(eng_);
    }

    std::vector<HealthField> extra_health_fields() const override {
        std::vector<HealthField> f;
        f.push_back(HealthField::make_bool("kv_fp8", inkling2_engine_is_kv_fp8(eng_)));
        if (inkling2_engine_is_kv_fp8(eng_)) {
            f.push_back(HealthField::make_u64("kv_fp8_group_size", 32ull));
        }
        f.push_back(HealthField::make_bool("fused_ragged_prefill", true));
        f.push_back(HealthField::make_string("dense_mode",
            inkling2_dense_mode_name(inkling2_engine_dense_mode(eng_))));
        f.push_back(HealthField::make_bool("q2_lm_head", inkling2_engine_q2_lm_head_enabled(eng_)));
        f.push_back(HealthField::make_u64("q2_lm_head_fallbacks", inkling2_engine_q2_lm_head_fallbacks(eng_)));
        f.push_back(HealthField::make_string("vision",
            !inkling2_engine_has_vision(eng_) ? "off" :
            (inkling2_engine_vision_is_fp8(eng_) ? "fp8" : "bf16")));
        f.push_back(HealthField::make_bool("dspark", inkling2_engine_has_dspark(eng_)));
        f.push_back(HealthField::make_bool("leviathan_dspark", inkling2_engine_leviathan_dspark_enabled(eng_)));
        f.push_back(HealthField::make_string("dspark_kv",
            !inkling2_engine_has_dspark(eng_) ? "off" :
            (inkling2_engine_dspark_kv_fp8(eng_) ? "fp8_g32" : "bf16")));
        if (inkling2_engine_has_dspark(eng_)) {
            f.push_back(HealthField::make_string("dspark_quant",
                inkling2_dspark_quant_name(inkling2_engine_dspark_quant(eng_))));
            f.push_back(HealthField::make_string("draft_vocab",
                inkling2_draft_vocab_mode_name(inkling2_engine_draft_vocab_mode(eng_))));
            f.push_back(HealthField::make_u64("draft_vocab_base_limit",
                (uint64_t)inkling2_engine_draft_vocab_base_limit(eng_)));
            f.push_back(HealthField::make_u64("draft_vocab_active_limit",
                (uint64_t)inkling2_engine_draft_vocab_active_limit(eng_)));
            f.push_back(HealthField::make_u64("draft_vocab_escalations",
                inkling2_engine_draft_vocab_escalations(eng_)));
        } else {
            f.push_back(HealthField::make_string("draft_vocab",
                inkling2_draft_vocab_mode_name(inkling2_engine_draft_vocab_mode(eng_))));
        }
        f.push_back(HealthField::make_u64("logical_layers", INK2_N_LOGICAL));
        f.push_back(HealthField::make_u64("loop_passes", INK2_LOOP_PASSES));
        f.push_back(HealthField::make_bool("suffix_spec", inkling2_engine_use_suffix(eng_)));
        f.push_back(HealthField::make_u64("lazy_graph_captures", inkling2_engine_lazy_graph_captures(eng_)));
        f.push_back(HealthField::make_bool("vmm_active", inkling2_engine_vmm_active(eng_)));
        f.push_back(HealthField::make_double("vmm_reserved_mb",
            (double)inkling2_engine_vmm_reserved_bytes(eng_) / (1024.0 * 1024.0)));
        f.push_back(HealthField::make_double("vmm_mapped_mb",
            (double)inkling2_engine_vmm_mapped_bytes(eng_) / (1024.0 * 1024.0)));
        const auto& svecs = inkling2_engine_steering_vectors(eng_);
        if (!svecs.empty()) {
            f.push_back(HealthField::make_u64("steering_num_layers", svecs[0].num_layers));
            f.push_back(HealthField::make_u64("steering_hidden_size", svecs[0].hidden_size));
            f.push_back(HealthField::make_u64("steering_rank", svecs[0].rank));
        }
        return f;
    }

    bool warmup_serving_graphs(double* out_warmup_ms = nullptr) override {
        return inkling2_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }

    uint64_t lazy_graph_captures() const override {
        return inkling2_engine_lazy_graph_captures(eng_);
    }

    void sync_stream() override { inkling2_engine_sync_stream(eng_); }
    void reset_session(uint32_t sess) override { inkling2_engine_reset_session(eng_, sess); }
    uint32_t session_pos(uint32_t sess) const override { return inkling2_engine_session_pos(eng_, sess); }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return inkling2_engine_set_session_pages(eng_, sess, pages, num_pages);
    }

    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return inkling2_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    BackendSnapshot alloc_snapshot() override {
        return static_cast<BackendSnapshot>(inkling2_engine_alloc_snapshot(eng_));
    }

    void free_snapshot(BackendSnapshot snap) override {
        inkling2_engine_free_snapshot(static_cast<Inkling2StateSnapshot*>(snap));
    }

    size_t snapshot_bytes() const override {
        return inkling2_engine_snapshot_bytes(eng_);
    }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        return inkling2_engine_save_snapshot(eng_, sess, static_cast<Inkling2StateSnapshot*>(snap));
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        return inkling2_engine_restore_snapshot(
            eng_, sess, static_cast<const Inkling2StateSnapshot*>(snap), restored_pos);
    }

    bool snapshot_has_block_spec(BackendSnapshot snap) const override {
        return inkling2_snapshot_has_dspark(static_cast<const Inkling2StateSnapshot*>(snap));
    }

    uint64_t snapshot_fingerprint() const override {
        return inkling2_engine_snapshot_fingerprint(eng_);
    }

    bool serialize_checkpoint(BackendSnapshot snap,
                              const int32_t* pages,
                              uint32_t num_pages,
                              uint32_t token_len,
                              std::vector<uint8_t>& out_payload) override {
        return inkling2_engine_serialize_checkpoint(
            eng_, static_cast<const Inkling2StateSnapshot*>(snap),
            pages, num_pages, token_len, out_payload);
    }

    bool deserialize_checkpoint(const uint8_t* payload,
                                size_t payload_bytes,
                                BackendSnapshot dst_snap,
                                const int32_t* dst_pages,
                                uint32_t num_pages,
                                uint32_t expected_token_len) override {
        return inkling2_engine_deserialize_checkpoint(
            eng_, payload, payload_bytes,
            static_cast<Inkling2StateSnapshot*>(dst_snap),
            dst_pages, num_pages, expected_token_len);
    }

    bool prepare_image(const uint8_t* raw_bytes,
                       size_t len,
                       ImageSpanPayload& out,
                       std::string& err) const override {
        if (!caps_.has_vision) {
            err = "Inkling-2 vision encoder is disabled (remove --no-vision to enable)";
            return false;
        }
        auto img = std::make_shared<Inkling2PreparedImage>();
        if (!inkling2_prepare_image_bytes(raw_bytes, len, *img, err)) {
            return false;
        }
        out.meta.tok_offset   = 0u;
        out.meta.tok_len      = img->num_tokens;
        out.meta.grid_t       = img->grid_t;
        out.meta.grid_h       = img->grid_h;
        out.meta.grid_w       = img->grid_w;
        out.meta.content_hash = img->content_hash;
        out.backend_data      = std::move(img);
        return true;
    }

    bool prefill_chunk(uint32_t sess,
                       const int32_t* tokens,
                       uint32_t T,
                       bool compute_next_token,
                       const SamplingParams* sampling,
                       int32_t* next_token_out,
                       bool init_spec_slot0) override {
        return inkling2_engine_prefill_chunk_ex(
            eng_, sess, tokens, T, compute_next_token, sampling, next_token_out, init_spec_slot0);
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
        return inkling2_engine_prefill_chunk_logprobs(
            eng_, sess, tokens, T, target_next_tokens, out_logprobs,
            compute_next_token, sampling, next_token_out, out_next_token_logprob);
    }

    bool prefill_chunk_multimodal(uint32_t sess,
                                  const int32_t* tokens,
                                  uint32_t T,
                                  const ImageSpanPayload* images,
                                  uint32_t num_images,
                                  uint32_t prompt_tok_offset,
                                  bool compute_next_token,
                                  const SamplingParams* sampling,
                                  int32_t* next_token_out,
                                  bool init_spec_slot0 = false) override {
        return inkling2_engine_prefill_chunk_multimodal(
            eng_, sess, tokens, T, images, num_images, prompt_tok_offset,
            compute_next_token, sampling, next_token_out, init_spec_slot0);
    }

    bool prefill_ragged_chunks(uint32_t n_items,
                               const RaggedChunkItem* items,
                               int32_t* next_tokens_out) override {
        if (items) {
            for (uint32_t i = 0u; i < n_items; ++i) {
                if (items[i].num_images > 0u && items[i].images != nullptr) {
                    return SparklesBackend::prefill_ragged_chunks(n_items, items, next_tokens_out);
                }
            }
        }
        return inkling2_engine_prefill_ragged(eng_, n_items, items, next_tokens_out);
    }

    bool decode_batch(uint32_t B,
                      const uint32_t* slot_ids,
                      const int32_t* input_tokens,
                      const SamplingParams* sampling_params,
                      int32_t* next_tokens_out) override {
        return inkling2_engine_decode_slots(
            eng_, B, slot_ids, input_tokens, sampling_params, next_tokens_out);
    }

    bool block_spec_slot_valid(uint32_t sess) const override {
        return inkling2_engine_dspark_slot_valid(eng_, sess);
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
                            bool /*allow_mtp*/,
                            bool allow_block_spec,
                            std::vector<int32_t>& emitted_out,
                            uint64_t* out_drafted,
                            uint64_t* out_accepted,
                            const SamplingParams* sampling,
                            bool ignore_eos) override {
        int32_t buf[16] = {};
        uint32_t cnt = 0u;
        if (!inkling2_engine_spec_step_slot0(
                eng_, cur_tok, max_emit, buf, &cnt, out_drafted, out_accepted,
                sampling, nullptr, nullptr, allow_block_spec, ignore_eos)) {
            return false;
        }
        emitted_out.assign(buf, buf + cnt);
        return true;
    }

    bool spec_step_batch(BatchSpecMode mode,
                         uint32_t B,
                         const uint32_t* slot_ids,
                         const int32_t* input_tokens,
                         const uint32_t* max_emit_per_slot,
                         bool allow_block_spec,
                         BatchSpecResult& result,
                         const SamplingParams* sampling_params = nullptr) override {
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
                            const SamplingParams* sampling_params = nullptr,
                            const uint8_t* ignore_eos_mask = nullptr) override {
        if (mode != BatchSpecMode::BLOCK_SPEC) return false;
        if (!result.out_tokens_stride8 || !result.out_counts || B == 0u) return false;
        int32_t stack_tmp8[32u * 8u];
        std::vector<int32_t> heap_tmp8;
        int32_t* tmp8 = stack_tmp8;
        if (B > 32u) {
            heap_tmp8.resize((size_t)B * 8u, 0);
            tmp8 = heap_tmp8.data();
        }
        if (!inkling2_engine_spec_step_batch(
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
        inkling2_engine_suffix_reset_slot(eng_, sess);
    }

    void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) override {
        inkling2_engine_suffix_observe_slot(eng_, sess, start_pos, tokens, n);
    }

    bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const override {
        return inkling2_engine_suffix_batch_has_match(eng_, B, slot_ids);
    }

    const std::vector<SteeringVectorInfo>& steering_vectors() const override {
        return inkling2_engine_steering_vectors(eng_);
    }

    void set_slot_steering(uint32_t sess,
                           int32_t vector_id,
                           float proj_scale,
                           float add_scale,
                           bool active,
                           bool prefill_active = false) override {
        inkling2_engine_set_slot_steering(eng_, sess, vector_id, proj_scale, add_scale,
                                          active, prefill_active);
    }

private:
    Inkling2Engine*     eng_         = nullptr;
    bool                owns_engine_ = true;
    BackendCapabilities caps_{};
};

static bool parse_inkling2_args(const CommonLoadOptions& common,
                                const std::vector<std::string>& args,
                                Inkling2RuntimeOptions& opts,
                                std::string& err) {
    opts = Inkling2RuntimeOptions{};
    opts.max_batch          = std::max(1u, std::min(32u, common.max_batch));
    opts.max_ctx            = common.max_ctx;
    opts.prefill_chunk      = std::min(4096u, std::max(32u, common.prefill_chunk));
    opts.paged_kv           = common.paged_kv;
    opts.kv_pool_pages      = common.kv_pool_pages;
    opts.use_cuda_graph     = common.use_cuda_graph;
    opts.enable_vision      = true; /* Enabled by default in server path unless --no-vision */
    opts.vision_fp8         = false;
    opts.steering_vec_paths = common.steering_vec_paths;

    for (size_t i = 0u; i < args.size(); ++i) {
        if (args[i] == "--kv-fp8") {
            opts.kv_fp8 = true;
        } else if (args[i] == "--kv-bf16") {
            opts.kv_fp8 = false;
        } else if (args[i] == "--dense-bf16") {
            opts.dense_mode = INK2_DENSE_BF16;
        } else if (args[i] == "--dense-fp8") {
            opts.dense_mode = INK2_DENSE_FP8;
        } else if (args[i] == "--dense-nvfp4-attn") {
            opts.dense_mode = INK2_DENSE_NVFP4_ATTN;
        } else if (args[i] == "--dense-int8") {
            opts.dense_mode = INK2_DENSE_INT8;
        } else if (args[i] == "--dspark") {
            opts.use_dspark = true;
        } else if (args[i] == "--dspark-bf16") {
            opts.use_dspark = true;
            opts.dspark_quant = INK2_DSPARK_BF16;
        } else if (args[i] == "--dspark-fp8") {
            opts.use_dspark = true;
            opts.dspark_quant = INK2_DSPARK_FP8;
        } else if (args[i] == "--dspark-nvfp4") {
            opts.use_dspark = true;
            opts.dspark_quant = INK2_DSPARK_NVFP4;
        } else if (args[i] == "--draft-vocab") {
            if (i + 1u >= args.size()) {
                err = "Missing value for --draft-vocab (expected auto|ascii|65536|32768|full)";
                return false;
            }
            const std::string& mode = args[++i];
            if (mode == "auto") {
                opts.draft_vocab_mode  = INK2_DRAFT_VOCAB_AUTO;
                opts.draft_vocab_limit = 0u;
                opts.draft_vocab_auto  = true;
            } else if (mode == "ascii") {
                opts.draft_vocab_mode  = INK2_DRAFT_VOCAB_ASCII;
                opts.draft_vocab_limit = 0u;
                opts.draft_vocab_auto  = true;
            } else if (mode == "65536") {
                opts.draft_vocab_mode  = INK2_DRAFT_VOCAB_65536;
                opts.draft_vocab_limit = 65536u;
                opts.draft_vocab_auto  = true;
            } else if (mode == "32768") {
                opts.draft_vocab_mode  = INK2_DRAFT_VOCAB_32768;
                opts.draft_vocab_limit = 32768u;
                opts.draft_vocab_auto  = true;
            } else if (mode == "full") {
                opts.draft_vocab_mode  = INK2_DRAFT_VOCAB_FULL;
                opts.draft_vocab_limit = INK2_VOCAB_UNPADDED;
                opts.draft_vocab_auto  = false;
            } else {
                err = "Invalid --draft-vocab mode: " + mode + " (expected auto|ascii|65536|32768|full)";
                return false;
            }
        } else if (args[i] == "--vision") {
            opts.enable_vision = true;
        } else if (args[i] == "--no-vision") {
            opts.enable_vision = false;
        } else if (args[i] == "--vision-fp8") {
            opts.enable_vision = true;
            opts.vision_fp8    = true;
        } else if (args[i] == "--vision-bf16") {
            opts.enable_vision = true;
            opts.vision_fp8    = false;
        } else if (args[i] == "--no-suffix-spec" || args[i] == "--no-suffix") {
            opts.use_suffix = false;
        } else {
            err = "Unknown inkling2 option: " + args[i];
            return false;
        }
    }
    return true;
}

class Inkling2BackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "inkling2"; }
    const char* default_model_name() const override { return "Inkling-2-Mini"; }

    bool can_load_model(const std::string& model_path) const override {
        std::ifstream ifs(model_path + "/config.json");
        if (!ifs) return false;
        std::string body((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return body.find("\"inkling2_loop\"") != std::string::npos;
    }

    void print_options_help(FILE* out) const override {
        std::fprintf(out,
                     "  [inkling2 backend options]\n"
                     "    --kv-bf16            Use BF16 KV cache (default)\n"
                     "    --kv-fp8             Use FP8 KV cache (experimental)\n"
                     "    --dense-bf16         Native BF16 dense attention & LM head (default)\n"
                     "    --dense-fp8          On-load FP8 E4M3 dense attention & LM head\n"
                     "    --dense-nvfp4-attn   On-load NVFP4 blk-16 attention + FP8 E4M3 LM head\n"
                     "    --dense-int8         On-load symmetric blk-128 INT8 dense attn & LM head\n"
                     "    --dspark             Enable lossless M=8 DSpark speculative decoding (FP8 default)\n"
                     "    --dspark-bf16        Enable DSpark with exact BF16 drafter weights\n"
                     "    --dspark-fp8         Enable DSpark with FP8 drafter weights\n"
                     "    --dspark-nvfp4       Enable DSpark with NVFP4 drafter weights\n"
                     "    --draft-vocab MODE   DSpark vocab shortlist: auto|ascii|65536|32768|full (default: auto)\n"
                     "    --vision             Enable native SM121 vision encoder (default on in server)\n"
                     "    --no-vision          Disable vision encoder (saves ~607 MiB VRAM)\n"
                     "    --vision-fp8         Use sensitivity-protected FP8 E4M3 vision encoder (L8..22 + proj_in)\n"
                     "    --no-suffix-spec     Disable per-slot CPU SuffixIndex n-gram speculation\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args, std::string& err) const override {
        CommonLoadOptions dummy{};
        Inkling2RuntimeOptions opts{};
        return parse_inkling2_args(dummy, backend_args, opts, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& /*backend_args*/) const override {
        return common.model_path.empty() ? std::string("models/Inkling-2-Mini") : common.model_path;
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(const std::string& tokenizer_dir,
                                                        std::string& err) const override {
        auto tok = std::make_unique<Inkling2Tokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "Failed to load Inkling2Tokenizer from " + tokenizer_dir;
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(const CommonLoadOptions& common,
                                                    const std::vector<std::string>& backend_args,
                                                    double* out_load_s,
                                                    std::string& err) const override {
        Inkling2RuntimeOptions opts{};
        if (!parse_inkling2_args(common, backend_args, opts, err)) return nullptr;
        Inkling2Engine* eng = inkling2_engine_create(common.model_path.c_str(), &opts, out_load_s);
        if (!eng) {
            err = "inkling2_engine_create failed for " + common.model_path;
            return nullptr;
        }
        return make_inkling2_backend(eng, true);
    }
};

} /* anonymous namespace */

std::unique_ptr<SparklesBackend> make_inkling2_backend(Inkling2Engine* eng, bool owns_engine) {
    return std::make_unique<Inkling2Backend>(eng, owns_engine);
}

std::unique_ptr<BackendFactory> make_inkling2_backend_factory() {
    return std::make_unique<Inkling2BackendFactory>();
}

} /* namespace sparkles */
