/*
 * Pure C++17 HF config.json & hybrid_layer_pattern parser for Mistral 5
 * (Nano & Flash — NemotronShortcutForConditionalGeneration / ForCausalLM).
 */

#include "m5_config.h"
#include "sparkles_json.h"

#include <sys/stat.h>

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

bool parse_layer_type_str(const std::string& s, M5LayerType& out) {
    if (s == "linear_attention" || s == "gdp") { out = M5_LAYER_GDP; return true; }
    if (s == "mlp" || s == "dense")            { out = M5_LAYER_MLP; return true; }
    if (s == "full_attention" || s == "attention") { out = M5_LAYER_FULL_ATTN; return true; }
    if (s == "shortcut_moe_attn")              { out = M5_LAYER_SHORTCUT_MOE_ATTN; return true; }
    if (s == "shortcut_moe_gdp")               { out = M5_LAYER_SHORTCUT_MOE_GDP; return true; }
    return false;
}

std::string resolve_config_path(const std::string& path) {
    if (dir_exists(path)) {
        const std::string hf = path + "/config.json";
        if (file_exists(hf)) return hf;
        const std::string mistral = path + "/params.json";
        if (file_exists(mistral)) return mistral;
        return hf;
    }
    if ((path.size() >= 11u && path.substr(path.size() - 11u) == "config.json") ||
        (path.size() >= 11u && path.substr(path.size() - 11u) == "params.json")) {
        return path;
    }
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        const std::string dir = path.substr(0, slash);
        if (file_exists(dir + "/config.json")) return dir + "/config.json";
        if (file_exists(dir + "/params.json")) return dir + "/params.json";
    }
    return path;
}

} /* anonymous namespace */

const char* m5_variant_name(M5Variant v) {
    switch (v) {
        case M5_VARIANT_AUTO:   return "auto";
        case M5_VARIANT_NANO:   return "mistral-5-nano";
        case M5_VARIANT_FLASH:  return "mistral-5-flash";
        case M5_VARIANT_CUSTOM: return "mistral-5-custom";
    }
    return "unknown";
}

const char* m5_layer_type_name(M5LayerType t) {
    switch (t) {
        case M5_LAYER_GDP:               return "linear_attention";
        case M5_LAYER_MLP:               return "mlp";
        case M5_LAYER_FULL_ATTN:         return "full_attention";
        case M5_LAYER_SHORTCUT_MOE_ATTN: return "shortcut_moe_attn";
        case M5_LAYER_SHORTCUT_MOE_GDP:  return "shortcut_moe_gdp";
    }
    return "unknown";
}

const char* m5_weight_format_name(M5WeightFormat fmt) {
    switch (fmt) {
        case M5_WEIGHT_BF16:         return "bf16";
        case M5_WEIGHT_MXFP8:        return "mxfp8";
        case M5_WEIGHT_NVFP4:        return "nvfp4";
        case M5_WEIGHT_MXFP4:        return "mxfp4";
        case M5_WEIGHT_FP8_TENSOR:   return "fp8_tensor";
        case M5_WEIGHT_FP8_CHANNEL:  return "fp8_channel";
        case M5_WEIGHT_FP8_BLOCK128: return "fp8_block128";
    }
    return "unknown";
}

const char* m5_dense_mode_name(M5DenseQuantMode mode) {
    switch (mode) {
        case M5_DENSE_AUTO:  return "auto";
        case M5_DENSE_BF16:  return "bf16";
        case M5_DENSE_FP8:   return "fp8";
        case M5_DENSE_NVFP4: return "nvfp4";
    }
    return "unknown";
}

bool m5_parse_hybrid_pattern(const std::string& pattern,
                             std::vector<M5LayerType>& out_types,
                             std::string& err) {
    out_types.clear();
    if (pattern.empty()) {
        err = "empty hybrid_layer_pattern";
        return false;
    }
    size_t i = 0u;
    while (i < pattern.size()) {
        const char c = pattern[i];
        if (i + 1u < pattern.size() && c == '*' && pattern[i + 1u] == 'E') {
            out_types.push_back(M5_LAYER_SHORTCUT_MOE_ATTN);
            i += 2u;
        } else if (i + 1u < pattern.size() && c == 'M' && pattern[i + 1u] == 'E') {
            out_types.push_back(M5_LAYER_SHORTCUT_MOE_GDP);
            i += 2u;
        } else if (c == 'M') {
            out_types.push_back(M5_LAYER_GDP);
            i += 1u;
        } else if (c == '-') {
            out_types.push_back(M5_LAYER_MLP);
            i += 1u;
        } else if (c == '*') {
            out_types.push_back(M5_LAYER_FULL_ATTN);
            i += 1u;
        } else {
            err = std::string("unexpected char '") + c + "' in hybrid_layer_pattern at index " +
                  std::to_string(i);
            return false;
        }
    }
    return !out_types.empty();
}

bool m5_is_model_dir(const std::string& model_path) {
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
    if (mt.find("nemotron_shortcut") != std::string::npos ||
        mt.find("mistral5") != std::string::npos ||
        mt.find("mistral_5") != std::string::npos ||
        mt == "ml5") {
        return true;
    }
    if (const sparkles::JsonValue* tc = root.get("text_config")) {
        const std::string tmt = json_str(tc, "model_type");
        if (tmt.find("nemotron_shortcut") != std::string::npos ||
            tmt.find("mistral5") != std::string::npos ||
            tmt == "ml5") {
            return true;
        }
    }
    if (const sparkles::JsonValue* arches = root.get("architectures")) {
        if (arches->is_array()) {
            for (const auto& a : arches->arr) {
                if (a.is_string() &&
                    (a.sval.find("NemotronShortcut") != std::string::npos ||
                     a.sval.find("Mistral5") != std::string::npos)) {
                    return true;
                }
            }
        }
    }
    /* Mistral-native params.json detection: hybrid_override_pattern / hybrid_layer_pattern + gdp_num_heads or wide_residual */
    if (!json_str(&root, "hybrid_override_pattern").empty() ||
        !json_str(&root, "hybrid_layer_pattern").empty()) {
        if (root.get("gdp_num_heads") || root.get("wide_residual_num_streams") ||
            root.get("moe_latent_size") || root.get("moe")) {
            return true;
        }
    }
    return false;
}

bool m5_load_config_json(const std::string& model_dir_or_file,
                         M5ModelConfig& out_cfg,
                         std::string& err) {
    const std::string cfg_path = resolve_config_path(model_dir_or_file);
    std::string raw;
    if (!read_text_file(cfg_path, raw)) {
        err = "cannot read config.json / params.json at " + cfg_path;
        return false;
    }
    sparkles::JsonValue root;
    std::string jerr;
    if (!sparkles::JsonParser::parse(raw, root, &jerr) || !root.is_object()) {
        err = "invalid config json (" + cfg_path + "): " + jerr;
        return false;
    }

    const sparkles::JsonValue* tc = root.get("text_config");
    const sparkles::JsonValue* text = (tc && tc->is_object()) ? tc : &root;
    const sparkles::JsonValue* moe_obj = text->get("moe");
    if (moe_obj && !moe_obj->is_object()) moe_obj = nullptr;
    const sparkles::JsonValue* gdp_obj = text->get("gdp");
    if (gdp_obj && !gdp_obj->is_object()) gdp_obj = nullptr;
    const sparkles::JsonValue* dsa_obj = text->get("dsa");
    if (dsa_obj && !dsa_obj->is_object()) dsa_obj = nullptr;
    const sparkles::JsonValue* res_obj = text->get("residual");
    if (res_obj && !res_obj->is_object()) res_obj = nullptr;
    const sparkles::JsonValue* wr_obj = res_obj ? res_obj->get("wide_residual") : nullptr;
    if (wr_obj && !wr_obj->is_object()) wr_obj = nullptr;
    const sparkles::JsonValue* wr_ret = wr_obj ? wr_obj->get("retention") : nullptr;
    if (wr_ret && !wr_ret->is_object()) wr_ret = nullptr;
    const sparkles::JsonValue* mtp_obj = text->get("mtp");
    if (mtp_obj && !mtp_obj->is_object()) mtp_obj = nullptr;

    M5ModelConfig cfg{};
    /* Support both HF config.json and Mistral-native params.json field names */
    cfg.hidden_size            = json_u32(text, "hidden_size", json_u32(text, "dim", M5NanoSpec::H));
    cfg.intermediate_size      = json_u32(text, "intermediate_size",
                                          json_u32(text, "hidden_dim",
                                                   cfg.hidden_size == M5FlashSpec::H ? M5FlashSpec::DENSE_I : M5NanoSpec::DENSE_I));
    cfg.vocab_size             = json_u32(text, "vocab_size", M5_VOCAB_SIZE);
    cfg.wide_streams           = json_u32(text, "wide_residual_num_streams",
                                          json_u32(wr_obj, "num_residuals", M5_WIDE_STREAMS));
    cfg.wide_learned_retention = json_bool(text, "wide_residual_learned_retention",
                                           wr_obj ? (wr_ret != nullptr) : true);
    cfg.wide_max_forget        = json_f32(text, "wide_residual_retention_max_forget",
                                          json_f32(wr_ret, "max_forget", M5_RETENTION_MAX_FORGET));
    cfg.residual_in_fp32       = json_bool(text, "residual_in_fp32", cfg.hidden_size == M5FlashSpec::H);
    cfg.tie_word_embeddings    = json_bool(text, "tie_word_embeddings",
                                           json_bool(text, "tied_embeddings", false));
    cfg.rms_norm_eps           = json_f32(text, "rms_norm_eps", json_f32(text, "norm_eps", M5_RMS_EPS));

    /* Attention & SDSA / DSA */
    cfg.num_attention_heads    = json_u32(text, "num_attention_heads",
                                          json_u32(text, "n_heads",
                                                   cfg.hidden_size == M5FlashSpec::H ? M5FlashSpec::HQ : M5NanoSpec::HQ));
    cfg.num_key_value_heads    = json_u32(text, "num_key_value_heads", json_u32(text, "n_kv_heads", M5_ATTN_HKV));
    cfg.head_dim               = json_u32(text, "head_dim", M5_ATTN_HEAD_DIM);
    cfg.index_num_heads        = json_u32(text, "index_num_heads",
                                          json_u32(dsa_obj, "n_heads", 1u));
    cfg.index_head_dim         = json_u32(text, "index_head_dim",
                                          json_u32(dsa_obj, "head_dim", M5_SDSA_INDEX_DIM));
    cfg.index_norm_eps         = json_f32(text, "index_norm_eps",
                                          json_f32(dsa_obj, "norm_eps", 1.0e-6f));
    cfg.dsa_sharing            = json_str(dsa_obj, "sharing", "");
    cfg.dsa_fp8_indexer        = json_bool(dsa_obj, "fp8_indexer", false);
    cfg.dsa_fp8_kv_cache       = json_bool(dsa_obj, "fp8_kv_cache", false);
    if (const sparkles::JsonValue* itk = text->get("index_topk")) {
        if (itk->is_null()) {
            cfg.index_topk = 0u;
        } else {
            cfg.index_topk = json_u32(text, "index_topk", 0u);
        }
    } else if (dsa_obj) {
        cfg.index_topk = json_u32(dsa_obj, "topk", 0u);
    } else {
        cfg.index_topk = 0u;
    }

    /* GDP linear attention */
    const uint32_t def_gdp_h   = (cfg.hidden_size == M5FlashSpec::H) ? M5FlashSpec::GDP_HEADS : M5NanoSpec::GDP_HEADS;
    cfg.gdp_num_heads          = json_u32(text, "gdp_num_heads",
                                          json_u32(gdp_obj, "n_v_heads", def_gdp_h));
    cfg.gdp_num_groups         = json_u32(text, "gdp_num_groups",
                                          json_u32(gdp_obj, "n_qk_heads", cfg.gdp_num_heads));
    cfg.gdp_key_head_dim       = json_u32(text, "gdp_key_head_dim",
                                          json_u32(gdp_obj, "qk_head_dim", M5_GDP_K_DIM));
    cfg.gdp_head_dim           = json_u32(text, "gdp_head_dim",
                                          json_u32(gdp_obj, "v_head_dim", M5_GDP_V_DIM));
    cfg.gdp_conv_kernel        = json_u32(text, "gdp_conv_kernel",
                                          json_u32(gdp_obj, "conv_kernel_size", M5_GDP_CONV_K));
    cfg.gdp_num_householder    = json_u32(text, "gdp_num_householder",
                                          json_u32(gdp_obj, "num_householder", M5_GDP_HOUSEHOLDER));
    cfg.gdp_norm_eps           = json_f32(text, "gdp_norm_eps", cfg.rms_norm_eps);
    const sparkles::JsonValue* gc = text->get("gdp_g_clamp_value");
    if (!gc && gdp_obj) {
        if (const sparkles::JsonValue* dec = gdp_obj->get("decay"); dec && dec->is_object()) {
            gc = dec->get("lower_bound");
        }
    }
    if (gc && gc->is_number()) {
        double dv = -20.0;
        if (gc->try_double(dv)) {
            cfg.gdp_has_g_clamp   = true;
            cfg.gdp_g_clamp_value = (float)dv;
        }
    }

    /* Shortcut Latent MoE (supports flat HF keys or Mistral-native `moe` sub-object) */
    cfg.n_routed_experts       = json_u32(text, "n_routed_experts",
                                          json_u32(moe_obj, "num_experts", M5_N_EXP));
    cfg.num_experts_per_tok    = json_u32(text, "num_experts_per_tok",
                                          json_u32(moe_obj, "num_experts_per_tok", M5_TOP_K));
    cfg.moe_latent_size        = json_u32(text, "moe_latent_size",
                                          json_u32(moe_obj, "expert_latent_dim",
                                                   json_u32(moe_obj, "latent_size",
                                                            cfg.hidden_size == M5FlashSpec::H ? M5FlashSpec::LATENT_DIM : M5NanoSpec::LATENT_DIM)));
    cfg.moe_intermediate_size  = json_u32(text, "moe_intermediate_size",
                                          json_u32(moe_obj, "expert_hidden_dim",
                                                   cfg.hidden_size == M5FlashSpec::H ? M5FlashSpec::MOE_I : M5NanoSpec::MOE_I));
    cfg.shared_intermediate_size = json_u32(text, "moe_shared_expert_intermediate_size",
                                            json_u32(moe_obj, "shared_expert_hidden_dim", cfg.moe_intermediate_size));
    cfg.moe_num_shared_experts = json_u32(text, "n_shared_experts",
                                          json_u32(moe_obj, "num_shared_experts", 1u));
    cfg.moe_renorm_strategy    = json_str(text, "moe_renorm_strategy",
                                          json_str(moe_obj, "renorm_strategy", "NORMALIZED_SIGMOID").c_str());
    cfg.moe_use_norm_before_up = json_bool(text, "moe_use_norm_before_up_proj",
                                           json_bool(moe_obj, "expert_latent_rms_norm", true));
    cfg.moe_shortcut_post_norm = json_bool(text, "moe_shortcut_post_norm", false);
    cfg.routed_scaling_factor  = json_f32(text, "routed_scaling_factor",
                                          json_f32(moe_obj, "routed_scale",
                                                   json_f32(moe_obj, "routed_scaling_factor", M5_ROUTED_SCALE_DEFAULT)));
    if (const sparkles::JsonValue* ac = text->get("activation_clamp_value")) {
        if (ac->is_null()) {
            cfg.activation_clamp_value = 0.0f;
        } else {
            cfg.activation_clamp_value = json_f32(text, "activation_clamp_value", M5_ACT_CLAMP_DEFAULT);
        }
    } else if (const sparkles::JsonValue* sc = text->get("squared_relu_tanh_clamp_scale")) {
        cfg.activation_clamp_value = sc->is_null() ? 0.0f : json_f32(text, "squared_relu_tanh_clamp_scale", M5_ACT_CLAMP_DEFAULT);
    } else {
        cfg.activation_clamp_value = M5_ACT_CLAMP_DEFAULT;
    }
    const std::string def_bspace = (cfg.hidden_size == M5FlashSpec::H) ? "logit" : "score";
    const std::string bspace = json_str(text, "moe_router_bias_space",
                                        json_str(moe_obj, "router_bias_space", def_bspace.c_str()).c_str());
    cfg.router_bias_space = (bspace == "logit") ? M5_ROUTER_BIAS_LOGIT : M5_ROUTER_BIAS_SCORE;

    /* MTP */
    cfg.num_nextn_predict_layers = json_u32(text, "num_nextn_predict_layers",
                                            json_u32(mtp_obj, "depth", 0u));
    cfg.mtp_use_repeated_layer   = json_bool(text, "mtp_use_repeated_layer", true);
    cfg.moe_shortcut_disable_mtp = json_bool(text, "moe_shortcut_disable_mtp",
                                             mtp_obj ? !json_bool(mtp_obj, "shortcut_moe", true) : false);

    /* Layer layout: prefer explicit layer_types[], fallback to hybrid_layer_pattern / hybrid_override_pattern */
    if (const sparkles::JsonValue* lt = text->get("layer_types")) {
        if (!lt->is_array() || lt->arr.empty()) {
            err = "config.json layer_types must be a non-empty array";
            return false;
        }
        cfg.layer_types.reserve(lt->arr.size());
        cfg.layer_ckpt_ids.reserve(lt->arr.size());
        for (size_t i = 0u; i < lt->arr.size(); ++i) {
            M5LayerType parsed = M5_LAYER_GDP;
            if (!lt->arr[i].is_string() || !parse_layer_type_str(lt->arr[i].sval, parsed)) {
                err = "unknown layer_types[" + std::to_string(i) + "] in config.json";
                return false;
            }
            cfg.layer_types.push_back(parsed);
            cfg.layer_ckpt_ids.push_back((uint32_t)i);
        }
        cfg.num_hidden_layers = (uint32_t)cfg.layer_types.size();
    } else {
        std::string pat = json_str(text, "hybrid_layer_pattern");
        if (pat.empty()) pat = json_str(text, "hybrid_override_pattern");
        if (pat.empty()) {
            pat = (cfg.hidden_size == M5FlashSpec::H) ? M5FlashSpec::HYBRID_PATTERN : M5NanoSpec::HYBRID_PATTERN;
        }
        if (!m5_parse_hybrid_pattern(pat, cfg.layer_types, err)) return false;
        cfg.layer_ckpt_ids.clear();
        cfg.layer_ckpt_ids.reserve(cfg.layer_types.size());
        for (size_t i = 0u; i < pat.size(); ) {
            cfg.layer_ckpt_ids.push_back((uint32_t)i);
            if (i + 1u < pat.size() && (pat[i] == '*' || pat[i] == 'M') && pat[i + 1u] == 'E') {
                i += 2u;
            } else {
                i += 1u;
            }
        }
        cfg.num_hidden_layers = (uint32_t)cfg.layer_types.size();
    }

    /* Multimodal Pixtral Vision Tower (HF `vision_config`, `vision_encoder`, or Mistral-native `multimodal.vision_encoder_args`) */
    const sparkles::JsonValue* mm_obj = root.get("multimodal");
    if (mm_obj && !mm_obj->is_object()) mm_obj = nullptr;
    const sparkles::JsonValue* vc = root.get("vision_config");
    if (!vc || !vc->is_object()) vc = root.get("vision_encoder");
    if ((!vc || !vc->is_object()) && mm_obj) vc = mm_obj->get("vision_encoder_args");
    if (vc && vc->is_object()) {
        cfg.has_vision_config        = true;
        cfg.image_token_id           = json_i32(&root, "image_token_id",
                                                json_i32(mm_obj, "image_token_id",
                                                         json_i32(vc, "image_token_id", 10)));
        cfg.vision_hidden_size       = json_u32(vc, "hidden_size", 1024u);
        cfg.vision_intermediate_size = json_u32(vc, "intermediate_size", 4096u);
        cfg.vision_num_layers        = json_u32(vc, "num_hidden_layers", json_u32(vc, "num_layers", 24u));
        cfg.vision_num_heads         = json_u32(vc, "num_attention_heads", json_u32(vc, "num_heads", 16u));
        cfg.vision_patch_size        = json_u32(vc, "patch_size", 16u);
        cfg.vision_spatial_merge     = json_u32(&root, "spatial_merge_size",
                                                json_u32(mm_obj, "spatial_merge_size",
                                                         json_u32(vc, "spatial_merge_size", 2u)));
        cfg.vision_max_image_size    = json_u32(vc, "max_image_size",
                                                json_u32(vc, "image_size", 1540u));
        cfg.vision_rope_theta        = json_f32(vc, "rope_theta", 10000.0f);
        cfg.projector_norm_eps       = json_f32(&root, "projector_norm_eps", cfg.rms_norm_eps);
        cfg.projector_bias           = json_bool(&root, "multimodal_projector_bias",
                                                 json_bool(mm_obj, "use_mlp_bias",
                                                           json_bool(vc, "adapter_bias", false)));
        cfg.projector_gelu_tanh      = json_bool(&root, "projector_gelu_tanh_approximate",
                                                 json_bool(mm_obj, "projector_gelu_tanh_approximate",
                                                           json_bool(vc, "projector_gelu_tanh_approximate", false)));
    }

    /* Quantization metadata (Mistral-native params.json `quantization` object) */
    const sparkles::JsonValue* q_obj = text->get("quantization");
    if (!q_obj || !q_obj->is_object()) q_obj = root.get("quantization");
    if (q_obj && q_obj->is_object()) {
        cfg.has_quantization_config       = true;
        cfg.quant_qscheme_act             = json_str(q_obj, "qscheme_act", "");
        cfg.quant_qformat_act             = json_str(q_obj, "qformat_act", "");
        cfg.quant_qdynamic_act            = json_bool(q_obj, "qdynamic_act", false);
        cfg.quant_qscheme_weight          = json_str(q_obj, "qscheme_weight", "");
        cfg.quant_qformat_weight          = json_str(q_obj, "qformat_weight", "");
        cfg.quant_use_ue8m0_for_qscales   = json_bool(q_obj, "use_ue8m0_for_qscales", false);
        cfg.quant_block_size_out          = json_u32(q_obj, "block_size_out", 1u);
        cfg.quant_block_size_in           = json_u32(q_obj, "block_size_in", 32u);
        cfg.quant_quantize_kv_a           = json_bool(q_obj, "quantize_kv_a", false);
        cfg.quant_quantize_attn_proj      = json_bool(q_obj, "quantize_attn_projections", false);
        cfg.quant_quantize_indexer_q_proj = json_bool(q_obj, "quantize_indexer_q_projection", false);
    }

    /* Identify variant */
    if (cfg.hidden_size == M5NanoSpec::H && cfg.num_hidden_layers == M5NanoSpec::NUM_LAYERS &&
        cfg.moe_latent_size == M5NanoSpec::LATENT_DIM) {
        cfg.variant = M5_VARIANT_NANO;
    } else if (cfg.hidden_size == M5FlashSpec::H && cfg.num_hidden_layers == M5FlashSpec::NUM_LAYERS &&
               cfg.moe_latent_size == M5FlashSpec::LATENT_DIM) {
        cfg.variant = M5_VARIANT_FLASH;
    } else {
        cfg.variant = M5_VARIANT_CUSTOM;
    }

    out_cfg = std::move(cfg);
    return true;
}
