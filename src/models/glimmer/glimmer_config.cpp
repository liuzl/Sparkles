/*
 * Pure C++17 HF config.json & generation_config.json parser for Muse-Glimmer
 * (`MuseGlimmerForConditionalGeneration` / `muse_glimmer` / `muse_glimmer_text`).
 */

#include "glimmer_config.h"
#include "sparkles_json.h"

#include <sys/stat.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>

namespace {

bool file_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool read_text_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

std::string parent_dir(const std::string& p) {
    const size_t slash = p.find_last_of('/');
    return (slash != std::string::npos) ? p.substr(0u, slash) : ".";
}

std::string resolve_config_path(const std::string& path) {
    if (dir_exists(path)) {
        return path + "/config.json";
    }
    if (path.size() >= 11u && path.substr(path.size() - 11u) == "config.json") {
        return path;
    }
    const std::string sib = parent_dir(path) + "/config.json";
    if (file_exists(sib)) return sib;
    return path;
}

uint32_t json_u32(const sparkles::JsonValue* obj, const char* key, uint32_t def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    int64_t iv = 0;
    if (v->try_int64(iv) && iv >= 0) return (uint32_t)iv;
    double dv = 0.0;
    if (v->try_double(dv) && dv >= 0.0) return (uint32_t)dv;
    return def;
}

int32_t json_i32(const sparkles::JsonValue* obj, const char* key, int32_t def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    int64_t iv = 0;
    if (v->try_int64(iv)) return (int32_t)iv;
    return def;
}

float json_f32(const sparkles::JsonValue* obj, const char* key, float def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    double dv = 0.0;
    if (v->try_double(dv)) return (float)dv;
    return def;
}

bool json_bool(const sparkles::JsonValue* obj, const char* key, bool def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_bool()) return def;
    return v->bval;
}

std::string json_str(const sparkles::JsonValue* obj, const char* key, const char* def = "") {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_string()) return def;
    return v->sval;
}

void push_unique_eos(std::vector<int32_t>& dst, int32_t id) {
    if (id < 0) return;
    if (std::find(dst.begin(), dst.end(), id) == dst.end()) {
        dst.push_back(id);
    }
}

void parse_eos_field(const sparkles::JsonValue* obj,
                     const char* key,
                     std::vector<int32_t>& out_ids,
                     int32_t& primary_eos) {
    if (!obj) return;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v) return;
    if (v->is_number()) {
        int64_t iv = 0;
        if (v->try_int64(iv) && iv >= 0) {
            primary_eos = (int32_t)iv;
            push_unique_eos(out_ids, (int32_t)iv);
        }
    } else if (v->is_array()) {
        bool first = true;
        for (const auto& item : v->arr) {
            int64_t iv = 0;
            if (item.is_number() && item.try_int64(iv) && iv >= 0) {
                if (first) {
                    primary_eos = (int32_t)iv;
                    first = false;
                }
                push_unique_eos(out_ids, (int32_t)iv);
            }
        }
    }
}

bool parse_layer_type_str(const std::string& s, GlimmerLayerType& out) {
    if (s == "sliding_attention" || s == "sliding_window" || s == "swa") {
        out = GLIMMER_LAYER_SLIDING_ATTN;
        return true;
    }
    if (s == "full_attention" || s == "full" || s == "global_attention") {
        out = GLIMMER_LAYER_FULL_ATTN;
        return true;
    }
    return false;
}

} /* anonymous namespace */

const char* glimmer_layer_type_name(GlimmerLayerType t) {
    switch (t) {
        case GLIMMER_LAYER_SLIDING_ATTN: return "sliding_attention";
        case GLIMMER_LAYER_FULL_ATTN:    return "full_attention";
    }
    return "unknown";
}

const char* glimmer_weight_format_name(GlimmerWeightFormat fmt) {
    switch (fmt) {
        case GLIMMER_WEIGHT_BF16:  return "bf16";
        case GLIMMER_WEIGHT_FP8:   return "fp8";
        case GLIMMER_WEIGHT_NVFP4: return "nvfp4";
    }
    return "unknown";
}

void glimmer_fill_default_layer_schedule(GlimmerModelConfig& cfg) {
    cfg.layer_types.resize(cfg.num_hidden_layers);
    cfg.layer_rope_theta.resize(cfg.num_hidden_layers);
    for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
        if ((i % 4u) == 3u) {
            cfg.layer_types[i]      = GLIMMER_LAYER_FULL_ATTN;
            cfg.layer_rope_theta[i] = 0.0f; /* NoPE */
        } else {
            cfg.layer_types[i]      = GLIMMER_LAYER_SLIDING_ATTN;
            cfg.layer_rope_theta[i] = cfg.default_rope_theta;
        }
    }
}

bool glimmer_is_model_dir(const std::string& model_path) {
    // Auto-detection also probes standalone Qwen4 weights. Never load these as JSON.
    constexpr char suffix[] = ".q4gb10";
    constexpr size_t len = sizeof(suffix) - 1;
    if (model_path.size() >= len && model_path.compare(model_path.size() - len, len, suffix) == 0 &&
        !dir_exists(model_path)) return false;
    const std::string cfg_path = resolve_config_path(model_path);
    if (!file_exists(cfg_path)) return false;
    std::string raw;
    if (!read_text_file(cfg_path, raw)) return false;
    sparkles::JsonValue root;
    if (!sparkles::JsonParser::parse(raw, root, nullptr) || !root.is_object()) return false;

    const std::string mt = json_str(&root, "model_type");
    if (mt == "muse_glimmer" || mt == "muse_glimmer_text" ||
        mt.find("muse_glimmer") != std::string::npos) {
        return true;
    }
    if (const sparkles::JsonValue* tc = root.get("text_config")) {
        const std::string tmt = json_str(tc, "model_type");
        if (tmt == "muse_glimmer" || tmt == "muse_glimmer_text" ||
            tmt.find("muse_glimmer") != std::string::npos) {
            return true;
        }
    }
    if (const sparkles::JsonValue* arches = root.get("architectures")) {
        if (arches->is_array()) {
            for (const auto& a : arches->arr) {
                if (a.is_string() && a.sval.find("MuseGlimmer") != std::string::npos) {
                    return true;
                }
            }
        }
    }
    return false;
}

std::string glimmer_discover_dflash2_dir(const std::string& model_dir) {
    if (model_dir.empty()) return {};

    std::string base = model_dir;
    while (base.size() > 1u && base.back() == '/') {
        base.pop_back();
    }
    if (!dir_exists(base) && file_exists(base)) {
        base = parent_dir(base);
    }

    auto is_dflash2_dir = [](const std::string& cand) -> bool {
        if (!dir_exists(cand)) return false;
        const std::string cfg_path = cand + "/config.json";
        if (!file_exists(cfg_path)) return false;
        if (!file_exists(cand + "/model.safetensors") &&
            !file_exists(cand + "/model.safetensors.index.json")) {
            return false;
        }
        std::string raw;
        if (!read_text_file(cfg_path, raw)) return false;
        sparkles::JsonValue root;
        if (!sparkles::JsonParser::parse(raw, root, nullptr) || !root.is_object()) return false;
        const sparkles::JsonValue* dc = root.get("dflash_config");
        return (dc != nullptr && dc->is_object());
    };

    const std::string cand_exact = base + "-assistant";
    if (is_dflash2_dir(cand_exact)) {
        return cand_exact;
    }

    /* Fallback: if target ends with "-NVFP4", also probe the BF16 sibling "<prefix>-assistant". */
    static constexpr const char kNvfp4Suffix[] = "-NVFP4";
    constexpr size_t kNvfp4Len = sizeof(kNvfp4Suffix) - 1u;
    if (base.size() > kNvfp4Len &&
        base.compare(base.size() - kNvfp4Len, kNvfp4Len, kNvfp4Suffix) == 0) {
        const std::string cand_bf16 = base.substr(0u, base.size() - kNvfp4Len) + "-assistant";
        if (is_dflash2_dir(cand_bf16)) {
            return cand_bf16;
        }
    }

    return {};
}

bool glimmer_load_config_json(const std::string& model_dir_or_file,
                              GlimmerModelConfig& out_cfg,
                              std::string& err) {
    const std::string cfg_path = resolve_config_path(model_dir_or_file);
    std::string raw;
    if (!read_text_file(cfg_path, raw)) {
        err = "cannot read config.json at " + cfg_path;
        return false;
    }
    sparkles::JsonValue root;
    std::string jerr;
    if (!sparkles::JsonParser::parse(raw, root, &jerr) || !root.is_object()) {
        err = "invalid config.json (" + cfg_path + "): " + jerr;
        return false;
    }

    GlimmerModelConfig cfg{};
    const sparkles::JsonValue* tc = root.get("text_config");
    if (!tc || !tc->is_object()) {
        tc = &root;
    }

    cfg.hidden_size             = json_u32(tc, "hidden_size",             cfg.hidden_size);
    cfg.intermediate_size       = json_u32(tc, "intermediate_size",       cfg.intermediate_size);
    cfg.num_hidden_layers       = json_u32(tc, "num_hidden_layers",       cfg.num_hidden_layers);
    cfg.num_attention_heads     = json_u32(tc, "num_attention_heads",     cfg.num_attention_heads);
    cfg.num_key_value_heads     = json_u32(tc, "num_key_value_heads",     cfg.num_key_value_heads);
    cfg.head_dim                = json_u32(tc, "head_dim",                cfg.head_dim);
    cfg.vocab_size              = json_u32(tc, "vocab_size",              cfg.vocab_size);
    cfg.max_position_embeddings = json_u32(tc, "max_position_embeddings", cfg.max_position_embeddings);
    cfg.sliding_window          = json_u32(tc, "sliding_window",          cfg.sliding_window);
    cfg.tie_word_embeddings     = json_bool(tc, "tie_word_embeddings",
                                            json_bool(&root, "tie_word_embeddings", cfg.tie_word_embeddings));

    cfg.rms_norm_eps            = json_f32(tc, "rms_norm_eps",            cfg.rms_norm_eps);
    cfg.post_norm_eps           = json_f32(tc, "post_norm_eps",           cfg.post_norm_eps);
    cfg.qk_scale_factor         = json_f32(tc, "qk_scale_factor",         cfg.qk_scale_factor);
    cfg.output_multiplier       = json_f32(tc, "output_multiplier",       cfg.output_multiplier);
    cfg.final_logit_softcapping = json_f32(tc, "final_logit_softcapping", cfg.final_logit_softcapping);

    /* Special token IDs (check text_config first, then top-level root) */
    cfg.bos_token_id   = json_i32(tc, "bos_token_id",   json_i32(&root, "bos_token_id",   cfg.bos_token_id));
    cfg.eos_token_id   = json_i32(tc, "eos_token_id",   json_i32(&root, "eos_token_id",   cfg.eos_token_id));
    cfg.eom_token_id   = json_i32(tc, "eom_token_id",   json_i32(&root, "eom_token_id",   cfg.eom_token_id));
    cfg.eot_token_id   = json_i32(tc, "eot_token_id",   json_i32(&root, "eot_token_id",   cfg.eot_token_id));
    cfg.pad_token_id   = json_i32(tc, "pad_token_id",   json_i32(&root, "pad_token_id",   cfg.pad_token_id));
    cfg.video_token_id = json_i32(&root, "video_token_id", json_i32(tc, "video_token_id", cfg.video_token_id));
    cfg.image_token_id = json_i32(&root, "image_token_id", json_i32(tc, "image_token_id", cfg.image_token_id));

    /* Collect EOS token IDs from config.json & optional sibling generation_config.json */
    std::vector<int32_t> eos_ids;
    parse_eos_field(tc,    "eos_token_id", eos_ids, cfg.eos_token_id);
    parse_eos_field(&root, "eos_token_id", eos_ids, cfg.eos_token_id);
    {
        const std::string gen_cfg_path = parent_dir(cfg_path) + "/generation_config.json";
        std::string gen_raw;
        sparkles::JsonValue gen_root;
        if (file_exists(gen_cfg_path) && read_text_file(gen_cfg_path, gen_raw) &&
            sparkles::JsonParser::parse(gen_raw, gen_root, nullptr) && gen_root.is_object()) {
            parse_eos_field(&gen_root, "eos_token_id", eos_ids, cfg.eos_token_id);
        }
    }
    if (eos_ids.empty()) {
        push_unique_eos(eos_ids, cfg.eos_token_id);
    }
    push_unique_eos(eos_ids, cfg.eot_token_id);
    cfg.eos_token_ids = std::move(eos_ids);

    /* Validate core dimensions */
    if (cfg.hidden_size == 0u || cfg.intermediate_size == 0u || cfg.num_hidden_layers == 0u ||
        cfg.num_attention_heads == 0u || cfg.num_key_value_heads == 0u ||
        cfg.head_dim == 0u || (cfg.head_dim & 1u) != 0u || cfg.vocab_size == 0u) {
        err = "invalid Muse-Glimmer dimensions in " + cfg_path;
        return false;
    }
    if ((cfg.num_attention_heads % cfg.num_key_value_heads) != 0u) {
        err = "num_attention_heads must be divisible by num_key_value_heads in " + cfg_path;
        return false;
    }

    /* Resolve default RoPE theta for sliding_attention and full_attention */
    float swa_theta  = json_f32(tc, "rope_theta", GLIMMER_DEFAULT_ROPE_THETA);
    float full_theta = 0.0f; /* NoPE by default on full_attention layers */
    if (const sparkles::JsonValue* rp = tc->get("rope_parameters")) {
        if (rp->is_object()) {
            if (const sparkles::JsonValue* srp = rp->get("sliding_attention")) {
                if (srp->is_object()) {
                    swa_theta = json_f32(srp, "rope_theta", swa_theta);
                }
            }
            if (const sparkles::JsonValue* frp = rp->get("full_attention")) {
                if (frp->is_object()) {
                    const sparkles::JsonValue* ft = frp->get("rope_theta");
                    if (ft && ft->is_number()) {
                        double dv = 0.0;
                        if (ft->try_double(dv) && dv > 0.0) full_theta = (float)dv;
                    }
                }
            }
            if (rp->get("rope_theta") && !rp->get("sliding_attention")) {
                swa_theta = json_f32(rp, "rope_theta", swa_theta);
            }
        }
    }
    cfg.default_rope_theta = swa_theta;

    /* Per-layer layer_types schedule */
    glimmer_fill_default_layer_schedule(cfg);
    if (const sparkles::JsonValue* lt = tc->get("layer_types")) {
        if (lt->is_array()) {
            if (lt->arr.size() != cfg.num_hidden_layers) {
                err = "layer_types length mismatch in " + cfg_path;
                return false;
            }
            for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
                GlimmerLayerType parsed = GLIMMER_LAYER_SLIDING_ATTN;
                if (!lt->arr[i].is_string() || !parse_layer_type_str(lt->arr[i].sval, parsed)) {
                    err = "unknown layer_type at layer " + std::to_string(i) + " in " + cfg_path;
                    return false;
                }
                cfg.layer_types[i]      = parsed;
                cfg.layer_rope_theta[i] = (parsed == GLIMMER_LAYER_FULL_ATTN) ? full_theta : swa_theta;
            }
        }
    }

    /* Optional explicit per-layer rope_theta array (overrides default schedule) */
    if (const sparkles::JsonValue* lrt = tc->get("layer_rope_theta")) {
        if (lrt->is_array()) {
            if (lrt->arr.size() != cfg.num_hidden_layers) {
                err = "layer_rope_theta length mismatch in " + cfg_path;
                return false;
            }
            for (uint32_t i = 0u; i < cfg.num_hidden_layers; ++i) {
                const sparkles::JsonValue& item = lrt->arr[i];
                if (item.is_null()) {
                    cfg.layer_rope_theta[i] = 0.0f;
                } else if (item.is_number()) {
                    double dv = 0.0;
                    cfg.layer_rope_theta[i] = (item.try_double(dv) && dv > 0.0) ? (float)dv : 0.0f;
                }
            }
        }
    }

    /* Parse vision_config + projector dimensions (Phase 3 metadata validation) */
    cfg.vision_out_hidden_size = json_u32(&root, "out_hidden_size", cfg.vision_out_hidden_size);
    cfg.projector_hidden_size  = json_u32(&root, "projector_hidden_size", cfg.projector_hidden_size);
    if (const sparkles::JsonValue* vc = root.get("vision_config")) {
        if (vc->is_object()) {
            cfg.has_vision_config        = true;
            cfg.vision_hidden_size       = json_u32(vc, "hidden_size",       cfg.vision_hidden_size);
            cfg.vision_intermediate_size = json_u32(vc, "intermediate_size", cfg.vision_intermediate_size);
            cfg.vision_num_layers        = json_u32(vc, "num_hidden_layers", cfg.vision_num_layers);
            cfg.vision_num_heads         = json_u32(vc, "num_attention_heads", cfg.vision_num_heads);
            cfg.vision_patch_size        = json_u32(vc, "patch_size",        cfg.vision_patch_size);
            cfg.vision_image_size        = json_u32(vc, "image_size",        cfg.vision_image_size);
            cfg.vision_out_hidden_size   = json_u32(vc, "out_hidden_size",   cfg.vision_out_hidden_size);
            cfg.projector_hidden_size    = json_u32(vc, "projector_hidden_size", cfg.projector_hidden_size);
            cfg.vision_spatial_merge     = json_u32(vc, "merge_size",
                                                    json_u32(vc, "spatial_merge_size", cfg.vision_spatial_merge));
        }
    }

    out_cfg = std::move(cfg);
    return true;
}
