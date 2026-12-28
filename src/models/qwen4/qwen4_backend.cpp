/*
 * Thin Qwen4-35B-A3B SparklesBackend & BackendFactory implementation.
 */

#include "core/sparkles_image.h"
#include "models/qwen4/qwen4_backend.h"
#include "models/qwen4/qwen4_config.h"
#include "models/qwen4/qwen4_bpe.h"

/* Pure-CPU vision preprocessing types & entrypoint implemented in qwen4_vision.cu
 * (kept layout-identical to qwen4_vision.h so qwen4_backend.cpp compiles with plain g++
 * without CUDA include paths). */
struct Qwen4VisionPreprocessConfig {
    uint64_t min_pixels       = 65536ull;
    uint64_t max_pixels       = 16777216ull;
    uint32_t patch_size       = 16u;
    uint32_t temporal_patch   = 2u;
    uint32_t spatial_merge    = 2u;
    uint32_t in_channels      = 3u;
    double   max_aspect_ratio = 200.0;
};

struct Qwen4VisionPreprocessedImage {
    uint32_t src_width      = 0u;
    uint32_t src_height     = 0u;
    uint32_t resized_width  = 0u;
    uint32_t resized_height = 0u;
    uint32_t grid_t         = 0u;
    uint32_t grid_h         = 0u;
    uint32_t grid_w         = 0u;
    uint32_t num_patches    = 0u;
    uint32_t num_tokens     = 0u;
    uint64_t content_hash   = 0ull;
    std::vector<float> patches_f32;
};

bool qwen4_vision_preprocess_rgb(
    const uint8_t* rgb,
    uint32_t width,
    uint32_t height,
    Qwen4VisionPreprocessedImage* out,
    const Qwen4VisionPreprocessConfig* cfg = nullptr,
    std::string* err = nullptr);

/* Disk checkpoint serialization helpers implemented in qwen4_engine.cu */
uint64_t qwen4_engine_snapshot_fingerprint(const Qwen4Engine* eng);
bool     qwen4_engine_serialize_checkpoint(Qwen4Engine* eng,
                                           const Qwen4HybridSnapshot* snap,
                                           const int32_t* pages,
                                           uint32_t num_pages,
                                           uint32_t token_len,
                                           std::vector<uint8_t>& out_payload);
bool     qwen4_engine_deserialize_checkpoint(Qwen4Engine* eng,
                                             const uint8_t* payload,
                                             size_t payload_bytes,
                                             Qwen4HybridSnapshot* dst_snap,
                                             const int32_t* dst_pages,
                                             uint32_t num_pages,
                                             uint32_t expected_token_len);

#include <sys/stat.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace sparkles {
bool prepare_qwen4_image(const uint8_t* raw_bytes, size_t len, ImageSpanPayload& out,
                         std::string& err, uint64_t pixel_limit) {
    uint32_t w = 0u, h = 0u;
    std::vector<uint8_t> rgb;
    if (!decode_image_rgb(raw_bytes, len, w, h, rgb, err, 16384u, pixel_limit)) {
        return false;
    }
    auto holder = std::make_shared<Qwen4VisionPreprocessedImage>();
    if (!qwen4_vision_preprocess_rgb(rgb.data(), w, h, holder.get(), nullptr, &err)) {
        return false;
    }
    out.meta.tok_offset   = 0u;
    out.meta.tok_len      = holder->num_tokens;
    out.meta.grid_t       = holder->grid_t;
    out.meta.grid_h       = holder->grid_h;
    out.meta.grid_w       = holder->grid_w;
    out.meta.content_hash = holder->content_hash;
    out.backend_data      = std::move(holder);
    return true;
}

namespace {

static uint32_t qwen4_default_solo_prefill_chunk() {
    uint32_t val = 8192u;
    const char* env = std::getenv("SPARKLES_QWEN4_DEFAULT_PREFILL_CHUNK");
    if (env && *env) {
        char* endp = nullptr;
        const unsigned long parsed = std::strtoul(env, &endp, 10);
        if (endp && endp != env && parsed >= 64ul && parsed <= 65536ul) {
            val = static_cast<uint32_t>(parsed);
        }
    }
    return val;
}

class Qwen4Backend final : public SparklesBackend {
public:
    Qwen4Engine* clef_source() { return eng_; }
    Qwen4Backend(Qwen4Engine* eng, bool owns_engine, bool vision_fp8 = false)
        : eng_(eng), owns_engine_(owns_engine), vision_fp8_(vision_fp8)
    {
        populate_caps();
    }

    ~Qwen4Backend() override {
        if (owns_engine_ && eng_) {
            qwen4_engine_free(eng_);
            eng_ = nullptr;
        }
    }

    const BackendCapabilities& caps() const override { return caps_; }

    double gpu_allocated_gb() const override {
        return qwen4_engine_gpu_allocated_gb(eng_);
    }

    std::vector<HealthField> extra_health_fields() const override {
        std::vector<HealthField> fields;
        fields.reserve(24u);
        fields.push_back(HealthField::make_bool("kv_fp8", qwen4_engine_is_kv_fp8(eng_)));
        fields.push_back(HealthField::make_bool("kv_nvfp4", qwen4_engine_is_kv_nvfp4(eng_)));
        fields.push_back(HealthField::make_bool("ple_disk", qwen4_engine_is_ple_disk(eng_)));
        fields.push_back(HealthField::make_u64("ple_fmt", (uint64_t)qwen4_engine_ple_fmt(eng_)));
        fields.push_back(HealthField::make_bool("moe_int3", qwen4_engine_has_moe_int3(eng_)));
        fields.push_back(HealthField::make_bool("moe_int3_down", qwen4_engine_has_moe_int3_down(eng_)));
        fields.push_back(HealthField::make_bool("dense_rht_nvfp4", qwen4_engine_has_dense_rht(eng_)));
        fields.push_back(HealthField::make_bool("dflash2", qwen4_engine_has_dflash2(eng_)));
        fields.push_back(HealthField::make_bool("dspark16", qwen4_engine_has_dspark16(eng_)));
        fields.push_back(HealthField::make_bool("lm_head_pca32", qwen4_engine_has_lm_head_pca32(eng_)));
        fields.push_back(HealthField::make_bool("dflash2_nvfp4", qwen4_engine_has_dflash2_nvfp4(eng_)));
        fields.push_back(HealthField::make_bool("dflash2_tree", qwen4_engine_has_dflash2_tree(eng_)));
        fields.push_back(HealthField::make_bool("batch_dflash2", qwen4_engine_has_batch_dflash2(eng_)));
        fields.push_back(HealthField::make_u64("batch_dflash2_cap", qwen4_engine_batch_dflash2_cap(eng_)));
        fields.push_back(HealthField::make_bool("gdn_state_bf16", qwen4_engine_is_gdn_state_bf16(eng_)));
        fields.push_back(HealthField::make_bool("batch_mtp", qwen4_engine_has_batch_mtp(eng_)));
        fields.push_back(HealthField::make_u64("batch_mtp_cap", qwen4_engine_batch_mtp_cap(eng_)));
        fields.push_back(HealthField::make_u64("batch_mtp_depth", qwen4_engine_batch_mtp_depth(eng_)));
        fields.push_back(HealthField::make_bool("mtp_adaptive", qwen4_engine_mtp_adaptive(eng_)));
        fields.push_back(HealthField::make_u64("draft_vocab", qwen4_engine_draft_vocab(eng_)));
        fields.push_back(HealthField::make_bool("draft_vocab_auto", qwen4_engine_draft_vocab_auto(eng_)));
        fields.push_back(HealthField::make_u64("lazy_graph_captures", qwen4_engine_lazy_graph_captures(eng_)));
        fields.push_back(HealthField::make_bool("vision_loaded", qwen4_engine_has_vision(eng_)));
        fields.push_back(HealthField::make_bool("vision_fp8", vision_fp8_ && qwen4_engine_has_vision(eng_)));
        return fields;
    }

    bool warmup_serving_graphs(double* out_warmup_ms) override {
        return qwen4_engine_warmup_serving_graphs(eng_, out_warmup_ms);
    }

    uint64_t lazy_graph_captures() const override {
        return qwen4_engine_lazy_graph_captures(eng_);
    }

    void sync_stream() override {
        qwen4_engine_sync_stream(eng_);
    }

    void reset_session(uint32_t sess) override {
        qwen4_engine_reset_session(eng_, sess);
    }

    uint32_t session_pos(uint32_t sess) const override {
        return qwen4_engine_session_pos(eng_, sess);
    }

    bool set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) override {
        return qwen4_engine_set_session_pages(eng_, sess, pages, num_pages);
    }

    bool copy_kv_page(int32_t dst_page, int32_t src_page) override {
        return qwen4_engine_copy_kv_page(eng_, dst_page, src_page);
    }

    size_t trim_kv_vmm(uint32_t max_live_page_plus_one) override {
        return qwen4_engine_trim_kv_vmm(eng_, max_live_page_plus_one);
    }

    BackendSnapshot alloc_snapshot() override {
        return static_cast<BackendSnapshot>(qwen4_engine_alloc_snapshot(eng_));
    }

    void free_snapshot(BackendSnapshot snap) override {
        qwen4_engine_free_snapshot(static_cast<Qwen4HybridSnapshot*>(snap));
    }

    size_t snapshot_bytes() const override {
        return qwen4_engine_snapshot_bytes(eng_);
    }

    bool save_snapshot(uint32_t sess, BackendSnapshot snap) override {
        return qwen4_engine_save_snapshot(eng_, sess, static_cast<Qwen4HybridSnapshot*>(snap));
    }

    bool restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) override {
        return qwen4_engine_restore_snapshot(
            eng_, sess, static_cast<const Qwen4HybridSnapshot*>(snap), restored_pos);
    }

    bool snapshot_has_mtp(BackendSnapshot snap) const override {
        return qwen4_engine_snapshot_has_mtp(static_cast<const Qwen4HybridSnapshot*>(snap));
    }

    bool snapshot_has_block_spec(BackendSnapshot snap) const override {
        return qwen4_engine_snapshot_has_dflash2(static_cast<const Qwen4HybridSnapshot*>(snap));
    }

    uint64_t snapshot_fingerprint() const override {
        return qwen4_engine_snapshot_fingerprint(eng_);
    }

    bool serialize_checkpoint(BackendSnapshot snap,
                              const int32_t* pages,
                              uint32_t num_pages,
                              uint32_t token_len,
                              std::vector<uint8_t>& out_payload) override {
        return qwen4_engine_serialize_checkpoint(
            eng_, static_cast<const Qwen4HybridSnapshot*>(snap),
            pages, num_pages, token_len, out_payload);
    }

    bool deserialize_checkpoint(const uint8_t* payload,
                                size_t payload_bytes,
                                BackendSnapshot dst_snap,
                                const int32_t* dst_pages,
                                uint32_t num_pages,
                                uint32_t expected_token_len) override {
        return qwen4_engine_deserialize_checkpoint(
            eng_, payload, payload_bytes, static_cast<Qwen4HybridSnapshot*>(dst_snap),
            dst_pages, num_pages, expected_token_len);
    }

    bool prepare_image(const uint8_t* raw_bytes,
                       size_t len,
                       ImageSpanPayload& out,
                       std::string& err) const override {
        if (!caps_.has_vision) {
            err = "vision encoder is not loaded";
            return false;
        }
        return prepare_qwen4_image(raw_bytes, len, out, err, 20000000ull);
    }

    bool prefill_chunk(uint32_t sess,
                       const int32_t* tokens,
                       uint32_t T,
                       bool compute_next_token,
                       const SamplingParams* sampling,
                       int32_t* next_token_out,
                       bool init_spec_slot0) override {
        return qwen4_engine_prefill_chunk(
            eng_, sess, tokens, T, compute_next_token, sampling, next_token_out, init_spec_slot0) && qwen4_engine_ple_step_ok(eng_);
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
        return qwen4_engine_prefill_chunk_logprobs(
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
                                  bool init_spec_slot0) override {
        if (num_images == 0u || images == nullptr) {
            return qwen4_engine_prefill_chunk(
                eng_, sess, tokens, T, compute_next_token, sampling, next_token_out, init_spec_slot0) && qwen4_engine_ple_step_ok(eng_);
        }
        std::vector<Qwen4VisionSpan> spans;
        if (!build_vision_spans(images, num_images, spans)) {
            return false;
        }
        return qwen4_engine_prefill_multimodal(
            eng_, sess, tokens, T,
            spans.data(), static_cast<uint32_t>(spans.size()), prompt_tok_offset,
            compute_next_token ? next_token_out : nullptr, nullptr,
            compute_next_token, sampling, init_spec_slot0) && qwen4_engine_ple_step_ok(eng_);
    }

    bool prefill_ragged_chunks(uint32_t n_items,
                               const RaggedChunkItem* items,
                               int32_t* next_tokens_out) override {
        bool any_images = false;
        if (items != nullptr) {
            for (uint32_t i = 0u; i < n_items; ++i) {
                if (items[i].num_images > 0u) {
                    if (items[i].images == nullptr) return false;
                    any_images = true;
                }
            }
        }
        if (!any_images) {
            return qwen4_engine_prefill_ragged_chunks(eng_, n_items, items, next_tokens_out) && qwen4_engine_ple_step_ok(eng_);
        }
        std::vector<std::vector<Qwen4VisionSpan>> per_item_spans(n_items);
        std::vector<Qwen4RaggedVisionSlice> slices(n_items);
        for (uint32_t i = 0u; i < n_items; ++i) {
            if (items[i].num_images > 0u) {
                if (!build_vision_spans(items[i].images, items[i].num_images, per_item_spans[i])) {
                    return false;
                }
                slices[i].images            = per_item_spans[i].data();
                slices[i].num_images        = static_cast<uint32_t>(per_item_spans[i].size());
                slices[i].prompt_tok_offset = items[i].prompt_tok_offset;
            }
        }
        return qwen4_engine_prefill_ragged_chunks_mm(
            eng_, n_items, items, slices.data(), next_tokens_out) && qwen4_engine_ple_step_ok(eng_);
    }

    bool decode_batch(uint32_t B,
                      const uint32_t* slot_ids,
                      const int32_t* input_tokens,
                      const SamplingParams* sampling_params,
                      int32_t* next_tokens_out) override {
        return qwen4_engine_decode_slots(eng_, B, slot_ids, input_tokens, sampling_params, next_tokens_out) && qwen4_engine_ple_step_ok(eng_);
    }

    bool set_slot_vocab_mask(uint32_t sess,
                             const uint32_t* mask_words,
                             uint32_t num_words) override {
        return qwen4_engine_set_slot_vocab_mask(eng_, sess, mask_words, num_words);
    }

    uint32_t mtp_slot_pos(uint32_t sess) const override {
        return qwen4_engine_mtp_slot_pos(eng_, sess);
    }

    bool block_spec_slot_valid(uint32_t sess) const override {
        return qwen4_engine_df_slot_valid(eng_, sess);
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
        return qwen4_engine_spec_step_slot0(
            eng_, cur_tok, max_emit, allow_mtp, allow_block_spec,
            emitted_out, out_drafted, out_accepted, sampling, ignore_eos) && qwen4_engine_ple_step_ok(eng_);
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
        if (!result.out_tokens_stride8 || !result.out_counts) return false;
        if (mode == BatchSpecMode::BLOCK_SPEC) {
            return qwen4_engine_decode_slots_dflash2(
                eng_, B, slot_ids, input_tokens, max_emit_per_slot, allow_block_spec,
                result.out_tokens_stride8, result.out_counts,
                &result.drafted, &result.accepted, &result.ran_block_verify,
                sampling_params, ignore_eos_mask) && qwen4_engine_ple_step_ok(eng_);
        }
        if (mode == BatchSpecMode::MTP1) {
            if (B == 0u || B > 32u) return false;
            int32_t tmp8[32u * 8u];
            uint32_t used_kd = 0u;
            if (!qwen4_engine_decode_slots_mtp(
                    eng_, B, slot_ids, input_tokens,
                    tmp8, result.out_counts,
                    &result.drafted, &result.accepted, sampling_params,
                    result.req_kd, &used_kd, ignore_eos_mask) || !qwen4_engine_ple_step_ok(eng_)) {
                return false;
            }
            for (uint32_t i = 0u; i < B; ++i) {
                const uint32_t cnt = std::min<uint32_t>(result.out_counts[i], 8u);
                int32_t* dst = result.out_tokens_stride8 + (size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT;
                const int32_t* src = tmp8 + (size_t)i * 8u;
                for (uint32_t k = 0u; k < cnt; ++k) dst[k] = src[k];
            }
            result.used_kd          = used_kd;
            result.ran_block_verify = false;
            return true;
        }
        return false;
    }

    void suffix_reset_slot(uint32_t sess) override {
        qwen4_engine_suffix_reset_slot(eng_, sess);
    }

    void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) override {
        qwen4_engine_suffix_observe_slot(eng_, sess, start_pos, tokens, n);
    }

    bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const override {
        return qwen4_engine_suffix_batch_has_match(eng_, B, slot_ids);
    }

    const std::vector<SteeringVectorInfo>& steering_vectors() const override {
        return qwen4_engine_steering_vectors(eng_);
    }

    void set_slot_steering(uint32_t sess,
                           int32_t vector_id,
                           float proj_scale,
                           float add_scale,
                           bool active,
                           bool prefill_active) override {
        qwen4_engine_set_slot_steering(eng_, sess, vector_id, proj_scale, add_scale, active, prefill_active);
    }

    bool needs_think_phase_truncation() const override {
        return qwen4_engine_think_topk_mode(eng_) > 0;
    }

    void set_decode_think_phase(bool in_think, int32_t spec_stop_token_id) override {
        qwen4_engine_set_decode_think_phase(eng_, in_think, spec_stop_token_id);
    }

    bool rewind_slot_to_pos(uint32_t sess, uint32_t target_pos) override {
        return qwen4_engine_rewind_slot_to_pos(eng_, sess, target_pos);
    }

private:
    static bool build_vision_spans(const ImageSpanPayload* images,
                                   uint32_t num_images,
                                   std::vector<Qwen4VisionSpan>& out_spans) {
        out_spans.clear();
        if (num_images == 0u) return true;
        if (!images) return false;
        out_spans.reserve(num_images);
        for (uint32_t i = 0u; i < num_images; ++i) {
            const auto* prep =
                static_cast<const Qwen4VisionPreprocessedImage*>(images[i].backend_data.get());
            if (!prep || prep->patches_f32.empty() || prep->num_patches == 0u) {
                return false;
            }
            Qwen4VisionSpan sp{};
            sp.tok_offset   = images[i].meta.tok_offset;
            sp.tok_len      = images[i].meta.tok_len;
            sp.grid_t       = images[i].meta.grid_t;
            sp.grid_h       = images[i].meta.grid_h;
            sp.grid_w       = images[i].meta.grid_w;
            sp.content_hash = images[i].meta.content_hash;
            sp.patches_f32  = prep->patches_f32.data();
            sp.num_patches  = prep->num_patches;
            out_spans.push_back(sp);
        }
        return true;
    }

    void populate_caps() {
        const Qwen4Config& c = qwen4_engine_config(eng_);
        caps_.model_arch           = "qwen4";
        caps_.default_model_name   = "Qwen4-35B-A3B";
        caps_.max_batch            = qwen4_engine_max_batch(eng_);
        caps_.max_ctx              = qwen4_engine_max_ctx(eng_);
        caps_.vocab_size           = c.vocab_size;
        caps_.prefill_chunk_cap          = qwen4_engine_prefill_chunk_cap(eng_);
        caps_.default_solo_prefill_chunk = qwen4_default_solo_prefill_chunk();
        caps_.paged_kv             = qwen4_engine_is_paged_kv(eng_);
        caps_.kv_page_tokens       = 16u;
        caps_.kv_pool_pages        = qwen4_engine_kv_pool_pages(eng_);
        caps_.max_pages_per_seq    = qwen4_engine_max_pages_per_seq(eng_);
        caps_.uses_state_snapshots = true;
        caps_.eos_token_ids.clear();
        caps_.eos_token_ids.push_back(c.eos_token_id_0);
        if (c.eos_token_id_1 != c.eos_token_id_0) {
            caps_.eos_token_ids.push_back(c.eos_token_id_1);
        }
        caps_.has_speculation      = qwen4_engine_has_speculation(eng_);
        caps_.has_block_spec       = qwen4_engine_has_dflash2(eng_) || qwen4_engine_has_dspark16(eng_);
        caps_.has_batch_block_spec = qwen4_engine_has_batch_dflash2(eng_);
        caps_.batch_block_spec_cap = qwen4_engine_batch_dflash2_cap(eng_);
        caps_.max_block_spec_emit  = qwen4_engine_max_block_spec_emit(eng_); /* Slot-0 3-step chained DFlash2 / Suffix-64 burst up to DFLASH2_MAX_TREE (32) */
        caps_.has_mtp              = qwen4_engine_has_mtp(eng_);
        caps_.has_batch_mtp        = qwen4_engine_has_batch_mtp(eng_);
        caps_.batch_mtp_cap        = qwen4_engine_batch_mtp_cap(eng_);
        caps_.batch_mtp_depth      = qwen4_engine_batch_mtp_depth(eng_);
        caps_.mtp_adaptive         = qwen4_engine_mtp_adaptive(eng_);
        caps_.has_suffix_spec      = qwen4_engine_has_suffix_spec(eng_);
        caps_.has_vision           = qwen4_engine_has_vision(eng_);
        caps_.image_token_id       = caps_.has_vision ? 248056 : -1;
        caps_.vision_spatial_merge = 2u;
        caps_.has_prompt_logprobs  = true;
        caps_.has_vocab_mask       = true;
    }

    Qwen4Engine*        eng_         = nullptr;
    bool                owns_engine_ = true;
    bool                vision_fp8_  = false;
    BackendCapabilities caps_{};
};

struct Qwen4ParsedArgs {
    Qwen4RuntimeOptions opts{};
    std::string         ple_dir;
    int                 dflash_shortlist = -1;
};

static bool path_is_file(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

static bool path_is_dir(const std::string& p) {
    if (p.empty()) return false;
    struct stat st{};
    return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

static std::string parent_dir_of(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0u) return "/";
    return path.substr(0u, slash);
}

static bool env_flag_enabled(const char* name, bool default_val) {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (strcmp(v, "false") == 0 || strcmp(v, "off") == 0) return false;
    return true;
}

static std::string discover_ple_q4_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_ple_q4.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_ple_q4.bin")) return "models/qwen4_ple_q4.bin";
    return {};
}

static std::string discover_ple_fp8_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_ple_fp8.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_ple_fp8.bin")) return "models/qwen4_ple_fp8.bin";
    return {};
}

static std::string discover_moe_int3_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_moe_int3_gu.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_moe_int3_gu.bin")) return "models/qwen4_moe_int3_gu.bin";
    return {};
}

static std::string discover_moe_int3_down_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_moe_int3_down.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_moe_int3_down.bin")) return "models/qwen4_moe_int3_down.bin";
    return {};
}

static std::string discover_dense_rht_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_dense_rht_nvfp4.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_dense_rht_nvfp4.bin")) return "models/qwen4_dense_rht_nvfp4.bin";
    return {};
}

static std::string discover_lm_pca32_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_lm_pca32.bin";
        if (path_is_file(cand)) return cand;
    }
    if (path_is_file("models/qwen4_lm_pca32.bin")) return "models/qwen4_lm_pca32.bin";
    return {};
}

static bool dir_is_dspark16(const std::string& d) {
    if (!path_is_dir(d)) return false;
    std::ifstream f(d + "/config.json", std::ios::binary);
    if (!f.is_open()) return false;
    char buf[8192];
    f.read(buf, sizeof(buf) - 1);
    buf[f.gcount()] = '\0';
    return (strstr(buf, "aldrise_q4_dspark16") != nullptr) ||
           (strstr(buf, "aldrise_q4_dspark24") != nullptr);
}

static std::string discover_dspark16_dir(const std::string& model_path) {
    auto ok_dir = [](const std::string& d) -> bool {
        return path_is_dir(d) && path_is_file(d + "/config.json") && dir_is_dspark16(d);
    };
    if (!model_path.empty()) {
        const std::string p1 = parent_dir_of(model_path) + "/Qwen4-35B-A3B-DSpark16";
        if (ok_dir(p1)) return p1;
        const std::string p2 = parent_dir_of(parent_dir_of(model_path)) + "/Qwen4-35B-A3B-DSpark16";
        if (ok_dir(p2)) return p2;
    }
    if (ok_dir("models/Qwen4-35B-A3B-DSpark16")) return "models/Qwen4-35B-A3B-DSpark16";
    return {};
}

static std::string discover_dflash2_dir(const std::string& model_path) {
    auto ok_dir = [](const std::string& d) -> bool {
        return path_is_dir(d) && path_is_file(d + "/config.json");
    };
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/Qwen4-35B-A3B-Dflash2";
        if (ok_dir(cand)) return cand;
    }
    if (ok_dir("models/Qwen4-35B-A3B-Dflash2")) return "models/Qwen4-35B-A3B-Dflash2";
    return {};
}

static std::string discover_vision_weights_file(const std::string& model_path) {
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/qwen4_vision.bin";
        if (path_is_file(cand)) return cand;
    }
    return {};
}

static std::string discover_tokenizer_dir(const std::string& model_path) {
    auto ok_tok = [](const std::string& d) -> bool {
        /* Qwen4Tokenizer::load() reads these two files (tokenizer.json is unused
         * and lives under tokenizer-compat/ in the upstream HF repo). */
        return path_is_dir(d) && path_is_file(d + "/tiktoken.model") &&
               path_is_file(d + "/tokenizer_config.json");
    };
    if (!model_path.empty()) {
        const std::string cand = parent_dir_of(model_path) + "/Qwen4-35B-A3B";
        if (ok_tok(cand)) return cand;
    }
    return "models/Qwen4-35B-A3B";
}

static bool parse_qwen4_backend_args(const CommonLoadOptions& common,
                                     const std::vector<std::string>& args,
                                     Qwen4ParsedArgs& out,
                                     std::string& err) {
    out = Qwen4ParsedArgs{};
    out.opts.max_batch        = std::max(1u, std::min(32u, common.max_batch));
    out.opts.max_ctx          = common.max_ctx;
    out.opts.prefill_chunk    = common.prefill_chunk;
    out.opts.paged_kv         = common.paged_kv;
    out.opts.kv_pool_pages    = common.kv_pool_pages;
    out.opts.use_cuda_graph   = common.use_cuda_graph;
    out.opts.steering_vec_paths = common.steering_vec_paths;

    /* Canonical v1.3.0 flagship defaults ON out-of-the-box:
     * NVFP4 KV + FP8 indexer + BF16 GDN state + DFlash2 NVFP4 + adaptive 23-node tree + SuffixIndex. */
    out.opts.kv_nvfp4         = true;
    out.opts.kv_fp8           = false;
    out.opts.indexer_fp8      = true;
    out.opts.gdn_state_bf16   = true;
    out.opts.dflash2_nvfp4    = true;
    out.opts.dflash2_adaptive = true;
    out.opts.dflash2_tree_cap = -1;
    out.opts.suffix_spec      = true;

    bool df_quant_explicit         = false;
    bool mtp_explicit              = false;
    bool draft_vocab_explicit      = false;
    bool draft_vocab_auto_explicit = false;
    bool no_mtp_tier               = false;
    bool no_dflash2        = false;
    bool no_ple_fp8        = false;
    bool no_ple_q4         = false;
    bool no_moe_int3       = false;
    bool no_moe_int3_down  = false;
    bool no_dense_rht      = false;
    bool no_vision         = false;
    bool suffix_explicit   = false;
    for (size_t i = 0u; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto need = [&](const std::string& flag, std::string& val) -> bool {
            if (i + 1u >= args.size()) {
                err = "Missing argument for " + flag;
                return false;
            }
            val = args[++i];
            return true;
        };

        std::string v;
        if (a == "--ple-dir") {
            if (!need(a, out.ple_dir)) return false;
        } else if (a == "--ple-fp8-file" || a == "--ple-file") {
            if (!need(a, out.opts.ple_fp8_file)) return false;
            out.opts.ple_fp8 = true;
            no_ple_fp8 = false;
        } else if (a == "--ple-q4-file") {
            if (!need(a, out.opts.ple_q4_file)) return false;
            out.opts.ple_fp8 = true;
            no_ple_fp8 = false;
            no_ple_q4  = false;
        } else if (a == "--no-ple-q4") {
            out.opts.ple_q4_file.clear();
            no_ple_q4 = true;
        } else if (a == "--moe-int3-file") {
            if (!need(a, out.opts.moe_int3_file)) return false;
            no_moe_int3 = false;
        } else if (a == "--no-moe-int3") {
            out.opts.moe_int3_file.clear();
            no_moe_int3 = true;
        } else if (a == "--moe-int3-down-file") {
            if (!need(a, out.opts.moe_int3_down_file)) return false;
            no_moe_int3_down = false;
        } else if (a == "--no-moe-int3-down") {
            out.opts.moe_int3_down_file.clear();
            no_moe_int3_down = true;
        } else if (a == "--dense-rht-file") {
            if (!need(a, out.opts.dense_rht_file)) return false;
            no_dense_rht = false;
        } else if (a == "--no-dense-rht") {
            out.opts.dense_rht_file.clear();
            no_dense_rht = true;
        } else if (a == "--lm-pca32-file") {
            if (!need(a, out.opts.lm_pca32_file)) return false;
        } else if (a == "--think-topk-mode") {
            if (!need(a, v)) return false;
            out.opts.think_topk_mode = (int)strtol(v.c_str(), nullptr, 10);
        } else if (a == "--ple-fp8") {
            out.opts.ple_fp8 = true;
            no_ple_fp8 = false;
        } else if (a == "--ple-disk") {
            out.opts.ple_disk = true;
            out.opts.ple_fp8 = true;
            no_ple_fp8 = false;
        } else if (a == "--no-ple-disk") {
            out.opts.ple_disk = false;
        } else if (a == "--no-ple-fp8") {
            out.opts.ple_fp8 = false;
            out.opts.ple_disk = false;
            out.opts.ple_fp8_file.clear();
            no_ple_fp8 = true;
        } else if (a == "--kv-fp8") {
            out.opts.kv_fp8 = true;
            out.opts.kv_nvfp4 = false;
        } else if (a == "--no-kv-fp8") {
            out.opts.kv_fp8 = false;
            out.opts.kv_nvfp4 = false;
        } else if (a == "--kv-nvfp4") {
            out.opts.kv_nvfp4 = true;
            out.opts.kv_fp8 = false;
        } else if (a == "--no-kv-nvfp4") {
            out.opts.kv_nvfp4 = false;
            out.opts.kv_fp8 = true;
        } else if (a == "--indexer-fp8") {
            out.opts.indexer_fp8 = true;
        } else if (a == "--no-indexer-fp8") {
            out.opts.indexer_fp8 = false;
        } else if (a == "--gdn-state-bf16") {
            out.opts.gdn_state_bf16 = true;
        } else if (a == "--gdn-state-fp32" || a == "--no-gdn-state-bf16") {
            out.opts.gdn_state_bf16 = false;
        } else if (a == "--prefill-mode") {
            if (!need(a, v)) return false;
            out.opts.prefill_mode = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        } else if (a == "--mtp") {
            if (!need(a, v)) return false;
            out.opts.mtp_depth = std::min(3u, (uint32_t)strtoul(v.c_str(), nullptr, 10));
            mtp_explicit = true;
        } else if (a == "--mtp-adaptive") {
            out.opts.mtp_adaptive = true;
        } else if (a == "--no-mtp-adaptive") {
            out.opts.mtp_adaptive = false;
        } else if (a == "--draft-vocab") {
            if (!need(a, v)) return false;
            if (v == "auto") {
                out.opts.draft_vocab = 65536u;
                out.opts.draft_vocab_auto = true;
                draft_vocab_auto_explicit = true;
            } else {
                out.opts.draft_vocab = (uint32_t)strtoul(v.c_str(), nullptr, 10);
            }
            draft_vocab_explicit = true;
        } else if (a == "--draft-vocab-auto") {
            out.opts.draft_vocab_auto = true;
            draft_vocab_auto_explicit = true;
        } else if (a == "--no-draft-vocab-auto") {
            out.opts.draft_vocab_auto = false;
            draft_vocab_auto_explicit = true;
        } else if (a == "--batch-mtp-cap") {
            if (!need(a, v)) return false;
            const uint32_t cap = (uint32_t)strtoul(v.c_str(), nullptr, 10);
            out.opts.batch_mtp_cap = (cap == 0u) ? 0u : std::max(2u, std::min(32u, cap));
        } else if (a == "--no-mtp-tier") {
            no_mtp_tier = true;
        } else if (a == "--dflash2" || a == "--dflash2-dir") {
            if (!need(a, out.opts.dflash2_dir)) return false;
            no_dflash2 = false;
        } else if (a == "--dspark16-dir") {
            if (!need(a, out.opts.dspark16_dir)) return false;
            no_dflash2 = false;
        } else if (a == "--no-dflash2") {
            out.opts.dflash2_dir.clear();
            out.opts.dspark16_dir.clear();
            no_dflash2 = true;
        } else if (a == "--dflash2-nvfp4") {
            out.opts.dflash2_nvfp4 = true;
            out.opts.dflash2_fp8   = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-fp8") {
            out.opts.dflash2_fp8   = true;
            out.opts.dflash2_nvfp4 = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-bf16") {
            out.opts.dflash2_fp8   = false;
            out.opts.dflash2_nvfp4 = false;
            df_quant_explicit      = true;
        } else if (a == "--dflash2-max-draft") {
            if (!need(a, v)) return false;
            out.opts.dflash2_max_draft = (uint32_t)strtoul(v.c_str(), nullptr, 10);
        } else if (a == "--dflash2-adaptive") {
            out.opts.dflash2_adaptive = true;
        } else if (a == "--no-dflash2-adaptive") {
            out.opts.dflash2_adaptive = false;
        } else if (a == "--dflash2-tree-cap") {
            if (!need(a, v)) return false;
            out.opts.dflash2_tree_cap = (int)strtol(v.c_str(), nullptr, 10);
        } else if (a == "--no-dflash2-tree") {
            out.opts.dflash2_tree_cap = 0;
        } else if (a == "--dflash-full-head") {
            out.dflash_shortlist = 0;
        } else if (a == "--dflash-shortlist") {
            if (!need(a, v)) return false;
            out.dflash_shortlist = (int)strtol(v.c_str(), nullptr, 10);
        } else if (a == "--suffix-spec") {
            out.opts.suffix_spec = true;
            suffix_explicit = true;
        } else if (a == "--no-suffix-spec") {
            out.opts.suffix_spec = false;
            suffix_explicit = true;
        } else if (a == "--vision-weights") {
            if (!need(a, out.opts.vision_weights_path)) return false;
            no_vision = false;
        } else if (a == "--vision-fp8") {
            out.opts.vision_fp8 = true;
        } else if (a == "--no-vision-fp8") {
            out.opts.vision_fp8 = false;
        } else if (a == "--no-vision") {
            out.opts.vision_weights_path.clear();
            no_vision = true;
        } else {
            err = "Unknown option: " + a;
            return false;
        }
    }

    /* Auto-discover companion PLE FP8/Q4, MoE INT3, PCA-32, DSpark-16/DFlash2 & Vision assets.
     * Prefer exact FP8 PLE by default so MOEI3GU1 (L2..L38) does not compound with 4-bit PLE
     * quantization noise on long greedy <think> rollouts or B=4 DFlash2 acceptance.
     * PLEQ4LM1 remains opt-in via --ple-q4-file or SPARKLES_PLE_Q4=1 (and automatic fallback
     * when qwen4_ple_fp8.bin is absent). */
    if (!no_ple_fp8 && out.opts.ple_fp8_file.empty() && out.opts.ple_q4_file.empty() && out.ple_dir.empty()) {
        if (!out.opts.ple_disk && !no_ple_q4 && env_flag_enabled("SPARKLES_PLE_Q4", false)) {
            const std::string ple_q4 = discover_ple_q4_file(common.model_path);
            if (!ple_q4.empty()) {
                out.opts.ple_q4_file = ple_q4;
                out.opts.ple_fp8 = true;
            }
        }
        if (out.opts.ple_q4_file.empty()) {
            const std::string ple_fp8 = discover_ple_fp8_file(common.model_path);
            if (!ple_fp8.empty()) {
                out.opts.ple_fp8_file = ple_fp8;
                out.opts.ple_fp8 = true;
            } else if (!out.opts.ple_disk && !no_ple_q4) {
                const std::string ple_q4 = discover_ple_q4_file(common.model_path);
                if (!ple_q4.empty()) {
                    out.opts.ple_q4_file = ple_q4;
                    out.opts.ple_fp8 = true;
                }
            }
        }
    }
    if (!no_moe_int3 && out.opts.moe_int3_file.empty() && env_flag_enabled("SPARKLES_MOE_INT3", true)) {
        out.opts.moe_int3_file = discover_moe_int3_file(common.model_path);
    }
    if (!no_moe_int3_down && out.opts.moe_int3_down_file.empty() && env_flag_enabled("SPARKLES_MOE_INT3_DOWN", true)) {
        out.opts.moe_int3_down_file = discover_moe_int3_down_file(common.model_path);
    }
    if (!no_dense_rht && out.opts.dense_rht_file.empty() && env_flag_enabled("SPARKLES_DENSE_RHT", true)) {
        out.opts.dense_rht_file = discover_dense_rht_file(common.model_path);
    }
    if (out.opts.lm_pca32_file.empty() && env_flag_enabled("SPARKLES_LM_HEAD_PCA32", false)) {
        out.opts.lm_pca32_file = discover_lm_pca32_file(common.model_path);
    }
    if (!no_dflash2 && out.opts.dflash2_dir.empty() && out.opts.dspark16_dir.empty()) {
        if (env_flag_enabled("SPARKLES_DSPARK16", false)) {
            out.opts.dspark16_dir = discover_dspark16_dir(common.model_path);
        }
        if (out.opts.dspark16_dir.empty()) {
            out.opts.dflash2_dir = discover_dflash2_dir(common.model_path);
        }
    }
    if (!no_vision && out.opts.vision_weights_path.empty()) {
        out.opts.vision_weights_path = discover_vision_weights_file(common.model_path);
    }
    if (no_dflash2 && !suffix_explicit) {
        out.opts.suffix_spec = false;
    }

    const bool has_dspark16_cfg = !out.opts.dspark16_dir.empty() ||
                                  (!out.opts.dflash2_dir.empty() && dir_is_dspark16(out.opts.dflash2_dir));
    if ((!out.opts.dflash2_dir.empty() || !out.opts.dspark16_dir.empty()) && !df_quant_explicit) {
        out.opts.dflash2_nvfp4 = true;
    }
    if (out.opts.mtp_adaptive && !mtp_explicit && !no_mtp_tier) {
        out.opts.mtp_depth = 3u;
    }
    if (out.opts.mtp_adaptive && !draft_vocab_explicit) {
        out.opts.draft_vocab = 65536u;
        if (!draft_vocab_auto_explicit) out.opts.draft_vocab_auto = true;
    }
    /* Automatic speculative tiering:
     *  - DSpark-16 (c1) -> Batched MTP-1 for B >= 2
     *  - DFlash2 (B=1..4) -> Batched MTP-1 for B >= 5 */
    if (!mtp_explicit && !out.opts.mtp_adaptive && !no_mtp_tier) {
        if (has_dspark16_cfg && out.opts.max_batch >= 2u) {
            out.opts.mtp_depth = 1u;
        } else if (!out.opts.dflash2_dir.empty() && out.opts.max_batch >= 5u) {
            out.opts.mtp_depth = 1u;
        }
    }
    return true;
}

static bool has_suffix(const std::string& s, const char* suf) {
    const size_t slen = strlen(suf);
    return s.size() >= slen && s.compare(s.size() - slen, slen, suf) == 0;
}

class Qwen4BackendFactory final : public BackendFactory {
public:
    const char* arch_name() const override { return "qwen4"; }
    const char* default_model_name() const override { return "Qwen4-35B-A3B"; }
    uint32_t default_solo_prefill_chunk() const override { return qwen4_default_solo_prefill_chunk(); }

    bool can_load_model(const std::string& model_path) const override {
        if (has_suffix(model_path, ".q4gb10")) return true;
        std::ifstream f(model_path, std::ios::binary);
        if (!f.is_open()) return false;
        char magic[8] = {};
        f.read(magic, sizeof(magic));
        return f.gcount() == 8 && memcmp(magic, Q4GB10_MAGIC, 8) == 0;
    }

    void print_options_help(FILE* out) const override {
        fprintf(out,
            "Qwen4 Backend Options (--arch qwen4, canonical flagship stack ON by default):\n"
            "  --ple-dir <dir>              HF safetensors dir for external PLE shards\n"
            "  --ple-fp8-file <path>        Pre-baked PLEFP8 or PLEQ4LM1 binary file (auto-discovered next to --model / models/)\n"
            "  --ple-q4-file <path>         Opt-in 4-bit Lloyd-Max PLEQ4LM1 binary (-9.9 GiB vs FP8; or SPARKLES_PLE_Q4=1)\n"
            "  --no-ple-q4                  Disable PLEQ4LM1 opt-in / fallback discovery (require FP8 PLE)\n"
            "  --moe-int3-file <path>       Dual-resident INT3 g128 MoE gate/up sidecar (MOEI3GU1, decode/verify only)\n"
            "  --no-moe-int3                Disable automatic qwen4_moe_int3_gu.bin discovery\n"
            "  --moe-int3-down-file <path>  Dual-resident INT3 g128 MoE down sidecar (MOEI3DN1, decode/verify only)\n"
            "  --no-moe-int3-down           Disable automatic qwen4_moe_int3_down.bin discovery\n"
            "  --dense-rht-file <path>      Dual-resident B16-RHT + H2-GPTQ NVFP4 dense sidecar (DENSEW4R1)\n"
            "  --no-dense-rht               Disable automatic qwen4_dense_rht_nvfp4.bin discovery\n"
            "  --lm-pca32-file <path>       Opt-in PCA-32 L2 exact-certificate greedy lm_head sidecar (LMPCA321)\n"
            "  --think-topk-mode <0|1|2>    <think> MoE Top-12 routing mode (0=off, 1=eq4_12, 2=renorm_12)\n"
            "  --dspark16-dir <dir>         Q4-DSpark-16 block-16 drafter dir (auto-detected via --dflash2 too)\n"
            "  --ple-disk / --no-ple-disk   Stream FP8 PLE rows on demand from disk (-20.5 GiB UMA, default: OFF)\n"
            "  --ple-fp8 / --no-ple-fp8     Enable/disable FP8 E4M3 PLE table\n"
            "  --kv-nvfp4 / --no-kv-nvfp4   QAT-native NVFP4 QSA KV cache (default: ON)\n"
            "  --kv-fp8 / --no-kv-fp8       Switch to FP8 E4M3 KV cache (or FP16 with --no-kv-fp8)\n"
            "  --indexer-fp8 / --no-indexer-fp8  FP8 E4M3 QSA indexer pool (default: ON)\n"
            "  --gdn-state-bf16 / --gdn-state-fp32  BF16 (default: ON) or FP32 GDN recurrent state S\n"
            "  --prefill-mode <0|1|2>       Prefill GEMM mode (default: 1)\n"
            "  --mtp <0..3>                 MTP draft depth (auto=1 when DFlash2 active & max-batch>=5)\n"
            "  --mtp-adaptive / --no-mtp-adaptive  Dynamic per-step Batched MTP depth kd in 1..mtp (auto-enables 64K auto-shortlist)\n"
            "  --draft-vocab <N|auto>       MTP draft lm_head vocab shortlist (0=full 248K, auto=65536 with EWMA auto-escalation)\n"
            "  --draft-vocab-auto / --no-draft-vocab-auto  Enable/disable EWMA auto-escalation to full 248K vocab (default: ON)\n"
            "  --batch-mtp-cap <N>          Max concurrent batch size for Batched MTP (2..32, 0=auto)\n"
            "  --no-mtp-tier                Disable automatic Batched MTP-1 tiering\n"
            "  --dflash2 <dir> / --no-dflash2  DFlash2 drafter dir (auto-discovered next to --model / models/)\n"
            "  --dflash2-nvfp4 / --dflash2-fp8 / --dflash2-bf16  DFlash2 weight precision (default: NVFP4)\n"
            "  --dflash2-max-draft <N>      Cap DFlash2 verify width (1..7)\n"
            "  --dflash2-adaptive / --no-dflash2-adaptive  Confidence-adaptive verify width (default: ON)\n"
            "  --dflash2-tree-cap <N> / --no-dflash2-tree  Forked c1 paged DFS tree verify (default: 23-node auto)\n"
            "  --dflash-full-head           Force full 248K DFlash2 draft lm_head (disables L2 shortlist+supp)\n"
            "  --dflash-shortlist <N>       Set DFlash2 static shortlist vocab size (default: 65536, 0=full 248K)\n"
            "  --suffix-spec / --no-suffix-spec  Zero-VRAM SuffixIndex drafter / hybrid (default: ON)\n"
            "  --vision-weights <path> / --no-vision  Q4VIS1 vision encoder sidecar (auto-discovered next to --model)\n"
            "  --vision-fp8 / --no-vision-fp8  W8A8 FP8 E4M3 cublasLt ViT (-432 MB VRAM, default: OFF)\n");
    }

    bool validate_options(const std::vector<std::string>& backend_args,
                          std::string& err) const override {
        CommonLoadOptions dummy{};
        Qwen4ParsedArgs parsed{};
        return parse_qwen4_backend_args(dummy, backend_args, parsed, err);
    }

    std::string default_tokenizer_dir(const CommonLoadOptions& common,
                                      const std::vector<std::string>& backend_args) const override {
        Qwen4ParsedArgs parsed{};
        std::string ignore_err;
        if (parse_qwen4_backend_args(common, backend_args, parsed, ignore_err) && !parsed.ple_dir.empty()) {
            return parsed.ple_dir;
        }
        return discover_tokenizer_dir(common.model_path);
    }

    std::unique_ptr<SparklesTokenizer> create_tokenizer(
        const std::string& tokenizer_dir,
        std::string& err) const override {
        auto tok = std::make_unique<Qwen4Tokenizer>();
        if (!tok->load(tokenizer_dir)) {
            err = "Failed to load Qwen4 tokenizer from " + tokenizer_dir;
            return nullptr;
        }
        return tok;
    }

    std::unique_ptr<SparklesBackend> create_backend(
        const CommonLoadOptions& common,
        const std::vector<std::string>& backend_args,
        double* out_load_s,
        std::string& err) const override {
        Qwen4ParsedArgs parsed{};
        if (!parse_qwen4_backend_args(common, backend_args, parsed, err)) {
            return nullptr;
        }
        if (parsed.dflash_shortlist >= 0) {
            qwen4::dflash2_set_default_shortlist_vocab((uint32_t)parsed.dflash_shortlist);
        }
        const char* kv_mode = parsed.opts.kv_nvfp4 ? "nvfp4" : (parsed.opts.kv_fp8 ? "fp8" : "fp16");
        fprintf(stderr,
                "[sparkles_server] Loading model %s (arch=qwen4, max_batch=%u, max_ctx=%u, prefill_chunk=%u, paged_kv=%d, "
                "kv=%s, idx_fp8=%d, gdn=%s, ple_disk=%d, dflash2=%d, tree=%d, suffix=%d, mtp=%u, mtp_adaptive=%d, draft_vocab=%u(auto=%d), vision=%d, vision_fp8=%d)...\n",
                common.model_path.c_str(), parsed.opts.max_batch, parsed.opts.max_ctx, parsed.opts.prefill_chunk,
                parsed.opts.paged_kv ? 1 : 0, kv_mode, parsed.opts.indexer_fp8 ? 1 : 0,
                parsed.opts.gdn_state_bf16 ? "bf16" : "fp32",
                parsed.opts.ple_disk ? 1 : 0,
                !parsed.opts.dflash2_dir.empty() ? 1 : 0,
                (!parsed.opts.dflash2_dir.empty() && parsed.opts.dflash2_tree_cap != 0) ? 1 : 0,
                parsed.opts.suffix_spec ? 1 : 0, parsed.opts.mtp_depth,
                parsed.opts.mtp_adaptive ? 1 : 0,
                parsed.opts.draft_vocab, parsed.opts.draft_vocab_auto ? 1 : 0,
                !parsed.opts.vision_weights_path.empty() ? 1 : 0,
                (!parsed.opts.vision_weights_path.empty() && parsed.opts.vision_fp8) ? 1 : 0);
        Qwen4Engine* eng = qwen4_engine_load(
            common.model_path.c_str(),
            parsed.ple_dir.empty() ? nullptr : parsed.ple_dir.c_str(),
            parsed.opts,
            out_load_s);
        if (!eng) {
            err = "Failed to load Qwen4 model from " + common.model_path;
            return nullptr;
        }
        return std::make_unique<Qwen4Backend>(eng, true, parsed.opts.vision_fp8 && qwen4_engine_has_vision(eng));
    }
};

} /* anonymous namespace */

std::unique_ptr<SparklesBackend> make_qwen4_backend(Qwen4Engine* eng, bool owns_engine) {
    if (!eng) return nullptr;
    return std::make_unique<Qwen4Backend>(eng, owns_engine);
}

std::unique_ptr<BackendFactory> make_qwen4_backend_factory() {
    return std::make_unique<Qwen4BackendFactory>();
}

Qwen4Engine* clef_source(SparklesBackend* backend) {
    auto q = dynamic_cast<Qwen4Backend*>(backend);
    return q ? q->clef_source() : nullptr;
}

} /* namespace sparkles */
