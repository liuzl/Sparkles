/*
 * Pure C++17 Host Verification Suite for Mistral 5 (Nano & Flash).
 *
 * Compiles & runs locally on macOS (arm64) and Linux/GB10 with ZERO CUDA dependency:
 *   1. M5 Nano & Flash hybrid_layer_pattern + config.json + auto-detection
 *   2. Sharded HF Safetensors reader (single-file & index.json, BF16/F32/F16/U8)
 *   3. Tekken n4-v6 & HF tokenizer.json + Mistral v15 chat template + M5StreamDecoder
 *   4. Wave 3 CPU Pixtral image preprocessing + PPM decode + content_hash stability
 *   5. Pure-C++ FP64 mathematical invariant verification (Wide Residual, 3-Householder
 *      GDP, Shortcut Latent MoE, Clamped ReLU², SDSA Top-K, MTP eh_proj)
 */

#include "m5_config.h"
#include "m5_safetensors.h"
#include "m5_tokenizer.h"
#include "m5_vision.h"
#define M5_CONSENSUS_SUFFIX_HOST_ONLY 1
#include "m5_engine_internal.h"
#include "sparkles_json.h"
#include "sparkles_protocol_adapters.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            return 1;                                                              \
        }                                                                          \
    } while (0)

namespace {

bool write_file_bytes(const std::string& path, const void* data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(data), (std::streamsize)n);
    return f.good();
}

bool write_text(const std::string& path, const std::string& s) {
    return write_file_bytes(path, s.data(), s.size());
}

uint16_t f32_to_bf16(float x) {
    uint32_t b = 0u;
    std::memcpy(&b, &x, 4u);
    b += 0x7FFFu + ((b >> 16) & 1u);
    return (uint16_t)(b >> 16);
}

int test_nano_flash_patterns_and_config(const std::string& tmp_dir) {
    std::vector<M5LayerType> nano_layers, flash_layers;
    std::string err;
    CHECK(m5_parse_hybrid_pattern(M5NanoSpec::HYBRID_PATTERN, nano_layers, err), err.c_str());
    CHECK(nano_layers.size() == M5NanoSpec::NUM_LAYERS, "Nano must have 44 merged HF layers");

    uint32_t n_gdp = 0, n_mlp = 0, n_sattn = 0, n_sgdp = 0;
    for (auto t : nano_layers) {
        if (t == M5_LAYER_GDP) ++n_gdp;
        else if (t == M5_LAYER_MLP) ++n_mlp;
        else if (t == M5_LAYER_SHORTCUT_MOE_ATTN) ++n_sattn;
        else if (t == M5_LAYER_SHORTCUT_MOE_GDP) ++n_sgdp;
    }
    CHECK(n_gdp == 12u && n_mlp == 4u && n_sattn == 8u && n_sgdp == 20u,
          "Nano layer counts mismatch (expected 12 GDP, 4 MLP, 8 SMoE-Attn, 20 SMoE-GDP)");

    CHECK(m5_parse_hybrid_pattern(M5FlashSpec::HYBRID_PATTERN, flash_layers, err), err.c_str());
    CHECK(flash_layers.size() == M5FlashSpec::NUM_LAYERS, "Flash must have 56 merged HF layers");
    n_gdp = n_mlp = n_sattn = n_sgdp = 0;
    for (auto t : flash_layers) {
        if (t == M5_LAYER_GDP) ++n_gdp;
        else if (t == M5_LAYER_MLP) ++n_mlp;
        else if (t == M5_LAYER_SHORTCUT_MOE_ATTN) ++n_sattn;
        else if (t == M5_LAYER_SHORTCUT_MOE_GDP) ++n_sgdp;
    }
    CHECK(n_gdp == 16u && n_mlp == 4u && n_sattn == 12u && n_sgdp == 24u,
          "Flash layer counts mismatch (expected 16 GDP, 4 MLP, 12 SMoE-Attn, 24 SMoE-GDP)");

    /* Test VLM NemotronShortcutForConditionalGeneration config.json parsing */
    const std::string flash_dir = tmp_dir + "/flash_cfg";
    ::mkdir(flash_dir.c_str(), 0755);
    const std::string flash_json = R"({
        "architectures": ["NemotronShortcutForConditionalGeneration"],
        "model_type": "nemotron_shortcut_vlm",
        "image_token_id": 10,
        "spatial_merge_size": 2,
        "projector_norm_eps": 1e-5,
        "text_config": {
            "model_type": "nemotron_shortcut",
            "hidden_size": 5632,
            "intermediate_size": 22528,
            "num_attention_heads": 32,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "index_head_dim": 128,
            "index_topk": 2048,
            "gdp_num_heads": 40,
            "gdp_num_groups": 40,
            "gdp_key_head_dim": 128,
            "gdp_head_dim": 64,
            "gdp_conv_kernel": 4,
            "gdp_num_householder": 3,
            "n_routed_experts": 512,
            "num_experts_per_tok": 10,
            "moe_latent_size": 1536,
            "moe_intermediate_size": 7168,
            "moe_shared_expert_intermediate_size": 7168,
            "moe_router_bias_space": "logit",
            "routed_scaling_factor": 3.16,
            "activation_clamp_value": 16.0,
            "residual_in_fp32": true,
            "num_nextn_predict_layers": 1,
            "vocab_size": 262144
        },
        "vision_config": {
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "patch_size": 16,
            "rope_theta": 10000.0
        }
    })";
    CHECK(write_text(flash_dir + "/config.json", flash_json), "write flash config.json");
    CHECK(m5_is_model_dir(flash_dir), "m5_is_model_dir must detect VLM NemotronShortcut");

    M5ModelConfig cfg{};
    CHECK(m5_load_config_json(flash_dir, cfg, err), err.c_str());
    CHECK(cfg.variant == M5_VARIANT_FLASH, "variant must be M5_VARIANT_FLASH");
    CHECK(cfg.hidden_size == 5632u && cfg.num_hidden_layers == 56u, "Flash H/L mismatch");
    CHECK(cfg.residual_in_fp32 == true, "Flash residual_in_fp32 must be true");
    CHECK(cfg.router_bias_space == M5_ROUTER_BIAS_LOGIT, "Flash router_bias_space must be LOGIT");
    CHECK(cfg.index_topk == 2048u, "SDSA topk must be 2048");
    CHECK(cfg.num_nextn_predict_layers == 1u, "MTP layer count mismatch");
    CHECK(cfg.has_vision_config && cfg.vision_hidden_size == 1024u && cfg.image_token_id == 10,
          "Vision config mismatch");
    CHECK(cfg.num_attn_layers() == 12u && cfg.num_gdp_layers() == 40u && cfg.num_moe_layers() == 36u,
          "Derived Flash layer counts mismatch");
    std::printf("[PASS] M5 Nano & Flash hybrid patterns + VLM config.json + auto-detection\n");
    return 0;
}

int test_sharded_safetensors(const std::string& tmp_dir) {
    const std::string st_dir = tmp_dir + "/st_sharded";
    ::mkdir(st_dir.c_str(), 0755);

    /* Shard 1: BF16 language-model and projector norms under separate prefixes. */
    {
        uint16_t vals[6] = {f32_to_bf16(1.0f), f32_to_bf16(-2.5f), f32_to_bf16(0.25f), f32_to_bf16(4.0f)};
        const std::string hdr = R"({
            "model.language_model.norm.weight":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]},
            "model.multi_modal_projector.norm.weight":{"dtype":"BF16","shape":[2],"data_offsets":[8,12]}
        })";
        uint64_t hlen = hdr.size();
        std::vector<uint8_t> buf(8u + hlen + sizeof(vals));
        std::memcpy(buf.data(), &hlen, 8u);
        std::memcpy(buf.data() + 8u, hdr.data(), hlen);
        std::memcpy(buf.data() + 8u + hlen, vals, sizeof(vals));
        CHECK(write_file_bytes(st_dir + "/shard-01.safetensors", buf.data(), buf.size()), "write shard 1");
    }
    /* Shard 2: F32 tensor under CausalLM prefix `model.residual_readout.logit` */
    {
        float vals[3] = {0.1f, -0.2f, 0.3f};
        const std::string hdr = R"({"model.residual_readout.logit":{"dtype":"F32","shape":[3],"data_offsets":[0,12]}})";
        uint64_t hlen = hdr.size();
        std::vector<uint8_t> buf(8u + hlen + sizeof(vals));
        std::memcpy(buf.data(), &hlen, 8u);
        std::memcpy(buf.data() + 8u, hdr.data(), hlen);
        std::memcpy(buf.data() + 8u + hlen, vals, sizeof(vals));
        CHECK(write_file_bytes(st_dir + "/shard-02.safetensors", buf.data(), buf.size()), "write shard 2");
    }
    const std::string idx = R"({
        "weight_map": {
            "model.language_model.norm.weight": "shard-01.safetensors",
            "model.multi_modal_projector.norm.weight": "shard-01.safetensors",
            "model.residual_readout.logit": "shard-02.safetensors"
        }
    })";
    CHECK(write_text(st_dir + "/model.safetensors.index.json", idx), "write index.json");

    sparkles::m5::M5SafetensorsReader r;
    std::string err;
    CHECK(r.open(st_dir, err), err.c_str());
    CHECK(r.num_shards() == 2u && r.num_tensors() == 3u, "shard/tensor count mismatch");

    const auto* t1 = r.find_lm("norm.weight");
    const auto* t2 = r.find_lm("residual_readout.logit");
    CHECK(t1 != nullptr && t2 != nullptr, "prefix-normalized lookup failed");
    const auto* projector_norm = r.find_vision("multi_modal_projector.norm.weight");
    CHECK(projector_norm && projector_norm->numel() == 2u, "HF projector norm lookup failed");
    std::vector<float> v1, v2;
    CHECK(r.read_as_f32(t1, v1) && v1.size() == 4u && std::fabs(v1[1] - (-2.5f)) < 1e-3f, "BF16->F32 decode failed");
    CHECK(r.read_as_f32(t2, v2) && v2.size() == 3u && std::fabs(v2[2] - 0.3f) < 1e-6f, "F32 decode failed");
    std::printf("[PASS] Sharded HF safetensors reader + VLM/CausalLM prefix normalization\n");
    return 0;
}

int test_mistral_native_params_and_consolidated(const std::string& tmp_dir) {
    const std::string ms_dir = tmp_dir + "/mistral_native";
    ::mkdir(ms_dir.c_str(), 0755);
    {
        std::ofstream f(ms_dir + "/params.json");
        f << R"({
          "dim": 3072,
          "hidden_dim": 12288,
          "n_heads": 16,
          "n_kv_heads": 1,
          "head_dim": 256,
          "vocab_size": 262144,
          "norm_eps": 1e-5,
          "hybrid_override_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
          "gdp_num_heads": 24,
          "wide_residual_num_streams": 3,
          "moe": {
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "latent_size": 768,
            "expert_hidden_dim": 4096,
            "shared_expert_hidden_dim": 4096,
            "routed_scaling_factor": 3.16
          },
          "vision_encoder": {
            "hidden_size": 1024,
            "intermediate_size": 4096,
            "num_layers": 24,
            "num_heads": 16,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "rope_theta": 10000.0
          }
        })";
    }
    CHECK(m5_is_model_dir(ms_dir), "params.json must auto-detect as M5 model dir");
    M5ModelConfig cfg{};
    std::string err;
    CHECK(m5_load_config_json(ms_dir, cfg, err), err.c_str());
    CHECK(cfg.variant == M5_VARIANT_NANO, "params.json Nano variant mismatch");
    CHECK(cfg.num_hidden_layers == 44u && cfg.n_routed_experts == 512u && cfg.moe_latent_size == 768u,
          "params.json MoE/layer dims mismatch");
    CHECK(cfg.has_vision_config && cfg.vision_num_layers == 24u && cfg.vision_patch_size == 16u,
          "params.json vision_encoder fields mismatch");

    /* Write consolidated.safetensors with Mistral-native tensor keys and verify aliases + streaming slice read */
    const std::vector<float> tok_w = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const std::vector<float> out_w = {-1.0f, -2.0f};
    const std::vector<float> vis_w = {0.25f, 0.5f};
    const std::string hdr =
        R"({"tok_embeddings.weight":{"dtype":"F32","shape":[3,2],"data_offsets":[0,24]},)"
        R"("output.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[24,32]},)"
        R"("vision_encoder.patch_conv.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[32,40]}})";
    {
        std::ofstream f(ms_dir + "/consolidated.safetensors", std::ios::binary);
        const uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        f.write(reinterpret_cast<const char*>(tok_w.data()), 24);
        f.write(reinterpret_cast<const char*>(out_w.data()), 8);
        f.write(reinterpret_cast<const char*>(vis_w.data()), 8);
    }

    sparkles::m5::M5SafetensorsReader r;
    CHECK(r.open(ms_dir, err), err.c_str());
    const auto* te = r.find_lm("embed_tokens.weight");
    const auto* lh = r.find_lm("lm_head.weight");
    const auto* vp = r.find_vision("vision_tower.patch_conv.weight");
    CHECK(te != nullptr && lh != nullptr && vp != nullptr, "Mistral-native alias resolution failed");

    std::vector<uint16_t> slice_bf16;
    CHECK(r.read_slice_as_bf16_u16(te, 2u, 4u, slice_bf16) && slice_bf16.size() == 4u,
          "read_slice_as_bf16_u16 failed");
    uint32_t b0 = (uint32_t)slice_bf16[0] << 16;
    float f0 = 0.0f;
    std::memcpy(&f0, &b0, sizeof(float));
    CHECK(std::fabs(f0 - 3.0f) < 1e-5f, "streaming slice value mismatch");

    std::printf("[PASS] Mistral-native params.json + consolidated.safetensors + aliases + streaming slice reader\n");
    return 0;
}

int test_tekken_tokenizer_and_v15_chat(const std::string& tmp_dir) {
    const std::string tok_dir = tmp_dir + "/tekken";
    ::mkdir(tok_dir.c_str(), 0755);

    /* Build minimal Tekken V15 JSON matching official Mistral-5-Nano special token IDs,
     * is_control flags ([THINK]/[\/THINK] = false, all others = true), and model_settings_builder. */
    std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1300,"version":"v15"},"special_tokens":[)";
    json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
    json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
    json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
    json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
    json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
    json += R"({"rank":5,"token_str":"[AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":6,"token_str":"[/AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":7,"token_str":"[TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":8,"token_str":"[/TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},)";
    json += R"({"rank":10,"token_str":"[IMG]","is_control":true},)";
    json += R"({"rank":11,"token_str":"<pad>","is_control":true},)";
    json += R"({"rank":12,"token_str":"[IMG_BREAK]","is_control":true},)";
    json += R"({"rank":13,"token_str":"[IMG_END]","is_control":true},)";
    json += R"({"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":32,"token_str":"[ARGS]","is_control":true},)";
    json += R"({"rank":33,"token_str":"[CALL_ID]","is_control":true},)";
    json += R"({"rank":34,"token_str":"[THINK]","is_control":false},)";
    json += R"({"rank":35,"token_str":"[/THINK]","is_control":false},)";
    json += R"({"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},)";
    json += R"({"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true})";
    json += R"(],"model_settings_builder":{"reasoning_effort":{"type":"enum","accepts_none":true,"default":"high","values":["low","high","max"]},"json_schema":{"type":"json_schema","accepts_none":false,"default":null}},"vocab":[)";

    /* Base64 encoder for byte vocabulary */
    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    for (int b = 0; b < 256; ++b) {
        if (b > 0) json += ",";
        std::string s(1u, (char)b);
        json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
    }
    /* Add multi-byte merges at ranks 256..260 */
    const std::vector<std::string> merges = {"He", "ll", "Hell", "Hello", " world"};
    for (size_t i = 0u; i < merges.size(); ++i) {
        json += ",{\"rank\":" + std::to_string(256u + i) + ",\"token_bytes\":\"" + b64_enc(merges[i]) + "\"}";
    }
    json += "]}";
    CHECK(write_text(tok_dir + "/tekken.json", json), "write tekken.json");

    sparkles::M5Tokenizer tok;
    CHECK(tok.load(tok_dir), "M5Tokenizer::load(tekken.json) failed");
    CHECK(tok.vocab_size() == 1300u && tok.eos_id() == 2 &&
          tok.think_open_id() == 34 && tok.think_close_id() == 35 &&
          tok.id_begin_tools == 5 && tok.id_tool_calls == 9 &&
          tok.id_args == 32 && tok.id_call_id == 33 &&
          tok.id_begin_settings == 36 && tok.id_end_settings == 37,
          "Tekken V15 special ids mismatch");
    CHECK(tok.default_reasoning_effort() == "high" && tok.reasoning_effort_accepts_none(),
          "model_settings_builder.reasoning_effort default/accepts_none mismatch");
    CHECK(tok.allowed_reasoning_efforts().size() == 3u &&
          tok.allowed_reasoning_efforts()[0] == "low" &&
          tok.allowed_reasoning_efforts()[1] == "high" &&
          tok.allowed_reasoning_efforts()[2] == "max",
          "model_settings_builder.reasoning_effort values mismatch");

    const std::string sample = "Hello world!";
    const auto ids = tok.encode(sample, true);
    CHECK(tok.decode(ids, true) == sample, "Tekken BPE roundtrip failed");

    /* Discrepancy 5: is_control respected on decode(..., skip_special=true):
     * - control tokens (<s>, </s>, [INST], unnamed reserved slots < 1000) ARE skipped
     * - non-control [THINK](34) / [/THINK](35) REMAIN visible in decode(..., skip_special=true) */
    CHECK(tok.is_control_token(tok.id_bos) && tok.is_control_token(tok.id_eos) &&
          tok.is_control_token(tok.id_begin_inst) && tok.is_control_token(500),
          "control and unnamed reserved slots must have is_control=true");
    CHECK(!tok.is_control_token(tok.id_begin_think) && !tok.is_control_token(tok.id_end_think),
          "[THINK] and [/THINK] must have is_control=false");
    {
        std::vector<int32_t> seq = {tok.id_bos, tok.id_begin_think};
        auto plan_ids = tok.encode("plan", false);
        seq.insert(seq.end(), plan_ids.begin(), plan_ids.end());
        seq.push_back(tok.id_end_think);
        auto ans_ids = tok.encode("Hello", false);
        seq.insert(seq.end(), ans_ids.begin(), ans_ids.end());
        seq.push_back(tok.id_eos);
        CHECK(tok.decode(seq, /*skip_special=*/true) == "[THINK]plan[/THINK]Hello",
              "decode(skip_special=true) must keep [THINK]/[/THINK] and skip <s>/</s>");
        CHECK(tok.decode(seq, /*skip_special=*/false) == "<s>[THINK]plan[/THINK]Hello</s>",
              "decode(skip_special=false) mismatch");
    }

    /* Discrepancies 1, 2, 3, 4:
     * Verify exact Mistral V15 block order:
     *   <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
     *       [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]
     *       [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]
     *       [INST]...[/INST]
     * with NO forced [THINK] prefill and NO [CALL_ID] in tool calls/results. */
    sparkles::ChatMessage sys{}; sys.role = "system"; sys.content = "Be concise.";
    sparkles::ChatMessage usr{}; usr.role = "user";
    sparkles::ChatContentPart img_p{}; img_p.kind = sparkles::ChatContentPart::Kind::IMAGE;
    img_p.image.meta.grid_h = 2u; img_p.image.meta.grid_w = 2u; img_p.image.meta.tok_len = 4u;
    sparkles::ChatContentPart txt_p{}; txt_p.kind = sparkles::ChatContentPart::Kind::TEXT;
    txt_p.text = "Describe this.";
    usr.parts = {img_p, txt_p};

    /* 1a. enable_thinking=1 with empty reasoning_effort uses model_settings_builder default ("high") */
    sparkles::ChatTemplateOptions opts{};
    opts.enable_thinking = 1;
    opts.tools_json      = {R"({"type":"function","function":{"name":"lookup"}})"};

    const auto rc = tok.apply_chat_template({sys, usr}, opts);
    CHECK(!rc.token_ids.empty() && rc.token_ids.front() == tok.id_bos, "must begin with BOS");
    CHECK(!rc.thinking_prefilled_open && rc.token_ids.back() == tok.id_end_inst,
          "V15 must NOT prefill [THINK]; prompt must end at [/INST]");
    CHECK(rc.images.size() == 1u && rc.images[0].meta.tok_len == 4u, "image span metadata missing");

    /* Assert exact V15 block order: BOS < SYSTEM < TOOLS < MODEL_SETTINGS < INST */
    auto find_tok = [&](int32_t tid) -> size_t {
        auto it = std::find(rc.token_ids.begin(), rc.token_ids.end(), tid);
        return (it == rc.token_ids.end()) ? SIZE_MAX : (size_t)(it - rc.token_ids.begin());
    };
    const size_t pos_bos   = find_tok(tok.id_bos);
    const size_t pos_sys0  = find_tok(tok.id_begin_system);
    const size_t pos_sys1  = find_tok(tok.id_end_system);
    const size_t pos_tool0 = find_tok(tok.id_begin_tools);
    const size_t pos_tool1 = find_tok(tok.id_end_tools);
    const size_t pos_set0  = find_tok(tok.id_begin_settings);
    const size_t pos_set1  = find_tok(tok.id_end_settings);
    const size_t pos_inst0 = find_tok(tok.id_begin_inst);
    const size_t pos_inst1 = find_tok(tok.id_end_inst);
    CHECK(pos_bos == 0u && pos_sys0 == 1u && pos_sys0 < pos_sys1 &&
          pos_sys1 + 1u == pos_tool0 && pos_tool0 < pos_tool1 &&
          pos_tool1 + 1u == pos_set0 && pos_set0 < pos_set1 &&
          pos_set1 + 1u == pos_inst0 && pos_inst0 < pos_inst1,
          "V15 block order must be <s> [SYSTEM_PROMPT] [AVAILABLE_TOOLS] [MODEL_SETTINGS] [INST]");
    /* Turn prefix-cache offsets must NEVER include a bare 1-token <s> (BOS) checkpoint;
     * for [system, user], only the post-[/SYSTEM_PROMPT] boundary (pos_tool0 > 1) is emitted. */
    CHECK(rc.turn_token_offsets.size() == 1u && rc.turn_token_offsets[0] == (uint32_t)pos_tool0 &&
          rc.turn_token_offsets[0] > 1u &&
          rc.turn_byte_offsets.size() == rc.turn_token_offsets.size() &&
          rc.turn_vis_offsets.size() == rc.turn_token_offsets.size(),
          "V15 [system, user] turn_token_offsets must skip 1-token BOS and mark post-system boundary");

    /* Discrepancy 2: Exact Python json.dumps spacing in [MODEL_SETTINGS] */
    const std::vector<int32_t> got_settings_toks(
        rc.token_ids.begin() + (std::ptrdiff_t)(pos_set0 + 1u),
        rc.token_ids.begin() + (std::ptrdiff_t)pos_set1);
    const std::string got_settings_str = tok.decode(got_settings_toks, false);
    CHECK(got_settings_str == R"({"reasoning_effort": "high"})",
          "MODEL_SETTINGS JSON must match Python json.dumps with space after colon");
    CHECK(got_settings_toks == tok.encode(R"({"reasoning_effort": "high"})", false),
          "MODEL_SETTINGS token boundary mismatch");

    /* Discrepancy 3: Unset options (default) vs non-thinking mode (enable_thinking=0 / effort="none"/"off") */
    {
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Hi";
        const auto rc_default = tok.apply_chat_template({u1}, sparkles::ChatTemplateOptions{});
        CHECK(tok.decode(rc_default.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST])",
              "unset options must resolve default reasoning_effort='high' from model_settings_builder");
        CHECK(rc_default.turn_token_offsets.empty(),
              "single-turn user prompt must NOT emit a 1-token [BOS] turn checkpoint");

        sparkles::ChatTemplateOptions no_think{};
        no_think.enable_thinking = 0;
        const auto rc_nt = tok.apply_chat_template({u1}, no_think);
        CHECK(tok.decode(rc_nt.token_ids, false) == "<s>[INST]Hi[/INST][THINK][/THINK]",
              "enable_thinking=0 must omit [MODEL_SETTINGS] and close empty [THINK][/THINK] when 'none' is not in builder values");
        CHECK(!rc_nt.thinking_prefilled_open, "non-thinking must not leave [THINK] open");
        auto rc_jinja_check = rc_nt;
        tok.annotate_jinja_render(rc_jinja_check);
        CHECK(rc_jinja_check.turn_token_offsets.empty(),
              "annotate_jinja_render must not emit a 1-token BOS offset before first [INST]");

        sparkles::ChatTemplateOptions effort_none{};
        effort_none.reasoning_effort = "none";
        const auto rc_none = tok.apply_chat_template({u1}, effort_none);
        CHECK(tok.decode(rc_none.token_ids, false) == "<s>[INST]Hi[/INST][THINK][/THINK]",
              "reasoning_effort='none' must omit [MODEL_SETTINGS] and close empty [THINK][/THINK] when 'none' is not in builder values");

        sparkles::ChatTemplateOptions no_agp = no_think;
        no_agp.add_generation_prompt = false;
        const auto rc_no_agp = tok.apply_chat_template({u1}, no_agp);
        CHECK(tok.decode(rc_no_agp.token_ids, false) == "<s>[INST]Hi[/INST]",
              "add_generation_prompt=false must not append empty [THINK][/THINK]");

        sparkles::ChatTemplateOptions effort_low{};
        effort_low.reasoning_effort = "low";
        const auto rc_low = tok.apply_chat_template({u1}, effort_low);
        CHECK(tok.decode(rc_low.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]Hi[/INST])",
              "explicit reasoning_effort='low' mismatch");
    }

    /* Discrepancy 4: Multi-turn assistant tool call + tool result must NOT emit deprecated [CALL_ID],
     * and tools/settings must only attach to the first user message. */
    {
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Lookup m5";
        sparkles::ChatMessage a1{}; a1.role = "assistant";
        sparkles::ChatToolCall tc{};
        tc.id = "call_abc123";
        tc.name = "lookup";
        tc.arguments = {{"q", "\"m5\""}};
        a1.tool_calls = {tc};
        sparkles::ChatMessage t1{}; t1.role = "tool"; t1.tool_call_id = "call_abc123"; t1.content = R"({"ok":true})";
        sparkles::ChatMessage u2{}; u2.role = "user"; u2.content = "Thanks";

        sparkles::ChatTemplateOptions tool_opts{};
        tool_opts.enable_thinking = 0;
        tool_opts.tools_json = {R"({"type":"function","function":{"name":"lookup"}})"};

        const auto rc_mt = tok.apply_chat_template({u1, a1, t1, u2}, tool_opts);
        CHECK(std::find(rc_mt.token_ids.begin(), rc_mt.token_ids.end(), tok.id_call_id) == rc_mt.token_ids.end(),
              "V15 must NOT emit deprecated [CALL_ID] token");
        CHECK(std::count(rc_mt.token_ids.begin(), rc_mt.token_ids.end(), tok.id_begin_tools) == 1,
              "[AVAILABLE_TOOLS] must only attach to the first user message");
        const std::string rendered_mt = tok.decode(rc_mt.token_ids, false);
        CHECK(rendered_mt ==
              R"(<s>[AVAILABLE_TOOLS][{"type":"function","function":{"name":"lookup"}}][/AVAILABLE_TOOLS][INST]Lookup m5[/INST][TOOL_CALLS]lookup[ARGS]{"q": "m5"}</s>[TOOL_RESULTS]{"ok":true}[/TOOL_RESULTS][INST]Thanks[/INST][THINK][/THINK])",
              "V15 multi-turn tool call / tool result rendering mismatch");
        CHECK(rc_mt.turn_token_offsets.size() == 3u &&
              rc_mt.turn_byte_offsets.size() == 3u &&
              rc_mt.turn_vis_offsets.size() == 3u,
              "V15 4-message multi-turn must record 3 non-BOS turn offsets");
        for (uint32_t off : rc_mt.turn_token_offsets) {
            CHECK(off > 1u, "V15 multi-turn must never emit a <=1 token BOS offset");
        }
    }

    /* Discrepancy 5 (SSE): Verify M5StreamDecoder with start_in_think=false splits [THINK]..[/THINK]
     * into reasoning vs content and parses [TOOL_CALLS]name[ARGS]{...} cleanly. */
    sparkles::StreamDecoderOptions sd_opts{};
    sd_opts.start_in_think   = false;
    sd_opts.split_think      = true;
    sd_opts.parse_tool_calls = true;
    auto dec = tok.create_stream_decoder(sd_opts);

    std::string reasoning, content;
    {
        const auto d0 = dec->push_token(tok.id_begin_think);
        CHECK(d0.reasoning.empty() && d0.content.empty(), "[THINK] must not leak when split_think=true");
    }
    for (int32_t id : tok.encode("plan", false)) reasoning += dec->push_token(id).reasoning;
    {
        const auto d1 = dec->push_token(tok.id_end_think);
        CHECK(d1.reasoning.empty() && d1.content.empty(), "[/THINK] must not leak when split_think=true");
    }
    for (int32_t id : tok.encode("Hello", false)) content += dec->push_token(id).content;
    dec->push_token(tok.id_tool_calls);
    for (int32_t id : tok.encode("lookup", false)) dec->push_token(id);
    dec->push_token(tok.id_args);
    for (int32_t id : tok.encode(R"({"q":"m5"})", false)) dec->push_token(id);
    const auto fin = dec->finish();
    CHECK(reasoning == "plan", "stream decoder reasoning split mismatch");
    CHECK(content == "Hello", "stream decoder content mismatch");
    CHECK(dec->has_tool_calls() && dec->completed_tool_calls().size() == 1u, "tool call parse failed");
    CHECK(dec->completed_tool_calls()[0].name == "lookup" &&
          dec->completed_tool_calls()[0].arguments_json == R"({"q":"m5"})",
          "tool call name/args mismatch");
    (void)fin;

    /* Also verify M5StreamDecoder with split_think=false keeps non-control [THINK]/[/THINK] visible */
    {
        sparkles::StreamDecoderOptions raw_sd{};
        raw_sd.start_in_think       = false;
        raw_sd.split_think          = false;
        raw_sd.skip_special_in_text = true;
        auto dec_raw = tok.create_stream_decoder(raw_sd);
        std::string raw_out;
        raw_out += dec_raw->push_token(tok.id_bos).content;
        raw_out += dec_raw->push_token(tok.id_begin_think).content;
        for (int32_t id : tok.encode("plan", false)) raw_out += dec_raw->push_token(id).content;
        raw_out += dec_raw->push_token(tok.id_end_think).content;
        raw_out += dec_raw->push_token(tok.id_eos).content;
        raw_out += dec_raw->finish().content;
        CHECK(raw_out == "[THINK]plan[/THINK]",
              "stream decoder with split_think=false must preserve non-control [THINK]/[/THINK] and skip <s>/</s>");
    }

    /* Also verify model_settings_builder with explicit "none" in allowed values emits {"reasoning_effort": "none"} */
    {
        const std::string tok_none_dir = tmp_dir + "/tekken_allows_none";
        ::mkdir(tok_none_dir.c_str(), 0755);
        std::string j2 = json;
        const std::string from_vals = R"("values":["low","high","max"])";
        const std::string to_vals   = R"("values":["none","low","high","max"])";
        const size_t vp = j2.find(from_vals);
        CHECK(vp != std::string::npos, "find values in test tekken json");
        j2.replace(vp, from_vals.size(), to_vals);
        CHECK(write_text(tok_none_dir + "/tekken.json", j2), "write tekken_allows_none.json");
        sparkles::M5Tokenizer tok2;
        CHECK(tok2.load(tok_none_dir), "load tekken_allows_none.json");
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Hi";
        sparkles::ChatTemplateOptions nt{}; nt.enable_thinking = 0;
        const auto rc2 = tok2.apply_chat_template({u1}, nt);
        CHECK(tok2.decode(rc2.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "none"}[/MODEL_SETTINGS][INST]Hi[/INST])",
              "enable_thinking=0 must emit reasoning_effort='none' when 'none' is in builder values");
    }

    /* Official Mistral V15 [MODEL_SETTINGS] "json_schema" serialization parity */
    {
        CHECK(tok.has_model_settings_json_schema(),
              "tekken.json with model_settings_builder.json_schema must set has_model_settings_json_schema()");
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Hi";

        /* 1. reasoning_effort + json_schema together (Python json.dumps spacing) */
        sparkles::ChatTemplateOptions js_opts{};
        js_opts.reasoning_effort = "low";
        js_opts.response_format_json_schema = R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})";
        const auto rc_js = tok.apply_chat_template({u1}, js_opts);
        CHECK(tok.decode(rc_js.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "low", "json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}}[/MODEL_SETTINGS][INST]Hi[/INST])",
              "MODEL_SETTINGS must emit both reasoning_effort and Python-spaced json_schema");

        /* 2. json_schema with thinking disabled (no reasoning_effort emitted, json_schema preserved + [THINK][/THINK] closed) */
        sparkles::ChatTemplateOptions js_nothink{};
        js_nothink.enable_thinking = 0;
        js_nothink.response_format_json_schema = R"({"type": "object"})";
        const auto rc_js_nt = tok.apply_chat_template({u1}, js_nothink);
        CHECK(tok.decode(rc_js_nt.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"json_schema": {"type": "object"}}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK])",
              "MODEL_SETTINGS with enable_thinking=0 must emit json_schema alone and close [THINK][/THINK]");
    }

    std::printf("[PASS] Tekken n4-v6 BPE + Mistral v15 chat template + is_control + M5StreamDecoder\n");
    return 0;
}

int test_tekken_v15_tool_arg_replay_hardening(const std::string& tmp_dir) {
    const std::string tok_dir = tmp_dir + "/tekken_9d4";
    ::mkdir(tok_dir.c_str(), 0755);

    std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1300,"version":"v15"},"special_tokens":[)";
    json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
    json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
    json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
    json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
    json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
    json += R"({"rank":5,"token_str":"[AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":6,"token_str":"[/AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":7,"token_str":"[TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":8,"token_str":"[/TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},)";
    json += R"({"rank":10,"token_str":"[IMG]","is_control":true},)";
    json += R"({"rank":11,"token_str":"<pad>","is_control":true},)";
    json += R"({"rank":12,"token_str":"[IMG_BREAK]","is_control":true},)";
    json += R"({"rank":13,"token_str":"[IMG_END]","is_control":true},)";
    json += R"({"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":32,"token_str":"[ARGS]","is_control":true},)";
    json += R"({"rank":33,"token_str":"[CALL_ID]","is_control":true},)";
    json += R"({"rank":34,"token_str":"[THINK]","is_control":false},)";
    json += R"({"rank":35,"token_str":"[/THINK]","is_control":false},)";
    json += R"({"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},)";
    json += R"({"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true})";
    json += R"(],"vocab":[)";

    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    for (int b = 0; b < 256; ++b) {
        if (b > 0) json += ",";
        std::string s(1u, (char)b);
        json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
    }
    json += "]}";
    CHECK(write_text(tok_dir + "/tekken.json", json), "write 9d4 tekken.json");

    sparkles::M5Tokenizer tok;
    CHECK(tok.load(tok_dir), "load 9d4 tekken.json");

    /* Helper: extract decoded [ARGS] payload for the k-th tool call in rc.token_ids */
    auto extract_args_payload = [&](const sparkles::RenderedChat& rc, size_t call_idx) -> std::string {
        size_t seen = 0u;
        for (size_t i = 0u; i < rc.token_ids.size(); ++i) {
            if (rc.token_ids[i] == tok.id_args) {
                if (seen == call_idx) {
                    std::vector<int32_t> span;
                    for (size_t j = i + 1u; j < rc.token_ids.size(); ++j) {
                        const int32_t t = rc.token_ids[j];
                        if (t == tok.id_tool_calls || t == tok.id_eos) break;
                        span.push_back(t);
                    }
                    return tok.decode(span, false);
                }
                ++seen;
            }
        }
        return {};
    };

    sparkles::ChatTemplateOptions no_think{};
    no_think.enable_thinking = 0;

    /* 1. Strict ensure_ascii=False JSON escaping for ALL control bytes (0x00..0x1f),
     *    quotes, backslashes, and non-ASCII UTF-8 (café, 日本語, αβγ, emoji). */
    {
        std::string all_ctrl;
        for (int c = 0; c < 0x20; ++c) all_ctrl.push_back((char)c);
        all_ctrl += "\"\\";
        all_ctrl += "café 日本語 αβγ 🚀";

        std::string expected_escaped =
            "\\u0000\\u0001\\u0002\\u0003\\u0004\\u0005\\u0006\\u0007"
            "\\b\\t\\n\\u000b\\f\\r"
            "\\u000e\\u000f\\u0010\\u0011\\u0012\\u0013\\u0014\\u0015"
            "\\u0016\\u0017\\u0018\\u0019\\u001a\\u001b\\u001c\\u001d\\u001e\\u001f"
            "\\\"\\\\"
            "café 日本語 αβγ 🚀";

        const std::string ctrl_key = std::string("key_café\n") + '\x01';
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Test escapes";
        sparkles::ChatMessage a1{}; a1.role = "assistant";
        sparkles::ChatToolCall tc{};
        tc.id   = "call_ctrl";
        tc.name = "emit_ctrl";
        tc.arguments = {
            {ctrl_key, all_ctrl},
            {"norm_unicode", R"("\u00e9 \u65e5\u672c\u8a9e \u03b1\u03b2\u03b3 \u000B\u0008\u000C")"},
        };
        a1.tool_calls = {tc};

        const auto rc = tok.apply_chat_template({u1, a1}, no_think);
        const std::string payload = extract_args_payload(rc, 0u);
        const std::string expected_payload =
            std::string("{\"key_café\\n\\u0001\": \"") + expected_escaped +
            "\", \"norm_unicode\": \"é 日本語 αβγ \\u000b\\b\\f\"}";
        CHECK(payload == expected_payload,
              "Track 9D-4: all 0x00..0x1f control escapes + ensure_ascii=False UTF-8 mismatch");

        sparkles::JsonValue parsed;
        std::string jerr;
        CHECK(sparkles::JsonParser::parse(payload, parsed, &jerr) && parsed.is_object(),
              "Track 9D-4: control-escaped [ARGS] payload must parse as valid JSON object");
        const auto* v0 = parsed.get(ctrl_key);
        CHECK(v0 && v0->is_string() && v0->sval == all_ctrl,
              "Track 9D-4: parsed JSON round-trip of all control chars + UTF-8 mismatch");
        const auto* v1 = parsed.get("norm_unicode");
        CHECK(v1 && v1->is_string() && v1->sval == std::string("é 日本語 αβγ \x0b\b\f"),
              "Track 9D-4: normalized unicode/control JSON round-trip mismatch");
    }

    /* 2. Valid JSON tool arguments replay: nested objects/arrays, server-style raw strings,
     *    primitives, leading-zero strings, raw cached override preservation, and
     *    M5StreamDecoder -> raw_xml_body -> raw_xml_override round-trip. */
    {
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Run tools";
        sparkles::ChatMessage a1{}; a1.role = "assistant";

        /* 2a. Structured tc.arguments (mixed raw unquoted strings + valid JSON values) */
        sparkles::ChatToolCall tc_struct{};
        tc_struct.id   = "call_struct";
        tc_struct.name = "search";
        tc_struct.arguments = {
            {"city", "Paris"},
            {"quoted", "\"already\""},
            {"empty", ""},
            {"zip", "01234"},
            {"count", "42"},
            {"ok", "true"},
            {"none", "null"},
            {"nested", R"({"arr":[1,2,{"lang":"日本語","note":"caf\u00e9"}],"flag":false})"},
        };

        /* 2b. Raw cached valid compact JSON via raw_xml_override (preserved verbatim for KV cache) */
        sparkles::ChatToolCall tc_cached{};
        tc_cached.id               = "call_cached";
        tc_cached.name             = "weather";
        tc_cached.raw_xml_override = R"({"city":"Tokyo","unit":"celsius","tags":["café","αβγ"]})";

        a1.tool_calls = {tc_struct, tc_cached};
        const auto rc = tok.apply_chat_template({u1, a1}, no_think);

        const std::string p0 = extract_args_payload(rc, 0u);
        const std::string exp0 =
            R"({"city": "Paris", "quoted": "already", "empty": "", "zip": "01234", "count": 42, "ok": true, "none": null, "nested": {"arr": [1, 2, {"lang": "日本語", "note": "café"}], "flag": false}})";
        CHECK(p0 == exp0, "Track 9D-4: structured nested/raw tool args canonicalization mismatch");

        sparkles::JsonValue parsed0;
        CHECK(sparkles::JsonParser::parse(p0, parsed0) && parsed0.is_object(),
              "Track 9D-4: structured [ARGS] payload must be valid JSON");

        const std::string p1 = extract_args_payload(rc, 1u);
        CHECK(p1 == tc_cached.raw_xml_override,
              "Track 9D-4: valid raw cached raw_xml_override must be preserved verbatim");

        /* 2c. Full M5StreamDecoder -> raw_xml_body -> raw_xml_override round-trip + visible key parity */
        sparkles::StreamDecoderOptions sd_opts{};
        sd_opts.split_think      = true;
        sd_opts.parse_tool_calls = true;
        auto dec = tok.create_stream_decoder(sd_opts);

        const std::string raw_args_tok = R"({"city": "Tokyo", "note": "café [ARGS] [CALL_ID] test"})";
        std::vector<int32_t> gen_toks;
        gen_toks.push_back(tok.id_tool_calls);
        for (int32_t id : tok.encode("get_weather", false)) gen_toks.push_back(id);
        gen_toks.push_back(tok.id_args);
        for (int32_t id : tok.encode(raw_args_tok, false)) gen_toks.push_back(id);
        for (int32_t id : gen_toks) dec->push_token(id);
        dec->finish();

        CHECK(dec->has_tool_calls() && dec->completed_tool_calls().size() == 1u,
              "Track 9D-4: M5StreamDecoder round-trip parse failed");
        const auto& cc = dec->completed_tool_calls()[0];
        CHECK(cc.name == "get_weather", "Track 9D-4: decoded tool name mismatch");
        CHECK(cc.arguments_json == R"({"city":"Tokyo","note":"café [ARGS] [CALL_ID] test"})",
              "Track 9D-4: decoded canonical arguments_json mismatch");
        CHECK(cc.raw_xml_body == raw_args_tok,
              "Track 9D-4: raw_xml_body must store ONLY raw [ARGS] payload without name[ARGS] prefix");

        /* Replay decoded tool call via raw_xml_override and verify exact token & visible-key parity */
        const auto rc_t1 = tok.apply_chat_template({u1}, no_think);
        gen_toks.push_back(tok.id_eos);
        const std::string t1_vis_key = tok.build_completed_turn_visible_key(
            rc_t1.visible_prefix_before_gen, gen_toks, false);

        sparkles::ChatMessage a_rep{}; a_rep.role = "assistant";
        sparkles::ChatToolCall tc_rep{};
        tc_rep.id               = cc.id;
        tc_rep.name             = cc.name;
        tc_rep.raw_xml_override = cc.raw_xml_body;
        a_rep.tool_calls        = {tc_rep};

        const auto rc_t2 = tok.apply_chat_template({u1, a_rep}, no_think);
        CHECK(extract_args_payload(rc_t2, 0u) == raw_args_tok,
              "Track 9D-4: replayed raw_xml_override must match exact Turn-1 [ARGS] payload");
        CHECK(rc_t2.visible_bytes == t1_vis_key,
              "Track 9D-4: Turn-2 visible_bytes must match Turn-1 build_completed_turn_visible_key");

        /* 2d. Legacy JSON array format in M5StreamDecoder with literal "[ARGS]" inside value */
        auto dec_arr = tok.create_stream_decoder(sd_opts);
        dec_arr->push_token(tok.id_tool_calls);
        const std::string arr_payload = R"([{"name":"echo","arguments":{"text":"literal [ARGS] inside"}}])";
        for (int32_t id : tok.encode(arr_payload, false)) dec_arr->push_token(id);
        dec_arr->finish();
        CHECK(dec_arr->has_tool_calls() && !dec_arr->has_tool_error() &&
              dec_arr->completed_tool_calls().size() == 1u &&
              dec_arr->completed_tool_calls()[0].name == "echo" &&
              dec_arr->completed_tool_calls()[0].arguments_json == R"({"text":"literal [ARGS] inside"})" &&
              dec_arr->completed_tool_calls()[0].raw_xml_body == R"({"text":"literal [ARGS] inside"})",
              "Track 9D-4: legacy JSON array containing literal [ARGS] must not mis-split");
    }

    /* 3. Safe quoting of malformed / truncated / non-JSON argument strings & tool specs */
    {
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Replay malformed";
        sparkles::ChatMessage a1{}; a1.role = "assistant";

        sparkles::ChatToolCall tc_trunc{};
        tc_trunc.name             = "fn_trunc";
        tc_trunc.raw_xml_override = R"({"city": "Paris")";

        sparkles::ChatToolCall tc_bare{};
        tc_bare.name             = "fn_bare";
        tc_bare.raw_xml_override = "bare unquoted text";

        static constexpr char kRawCtrl[] = "line1\n\"quoted\"\t\x00\x01\b\f\r café 日本語";
        sparkles::ChatToolCall tc_raw_ctrl{};
        tc_raw_ctrl.name             = "fn_ctrl";
        tc_raw_ctrl.raw_xml_override = std::string(kRawCtrl, sizeof(kRawCtrl) - 1u);

        sparkles::ChatToolCall tc_unescaped_nl{};
        tc_unescaped_nl.name             = "fn_badjson";
        tc_unescaped_nl.raw_xml_override = "{\"a\": \"raw\nnewline\"}";

        sparkles::ChatToolCall tc_ws{};
        tc_ws.name             = "fn_ws";
        tc_ws.raw_xml_override = "   ";

        sparkles::ChatToolCall tc_bad_arg{};
        tc_bad_arg.name      = "fn_bad_arg";
        tc_bad_arg.arguments = {{"broken", R"({"unclosed": [1, 2)"}, {"raw_nl", "a\nb\x07"}};

        a1.tool_calls = {tc_trunc, tc_bare, tc_raw_ctrl, tc_unescaped_nl, tc_ws, tc_bad_arg};

        sparkles::ChatTemplateOptions tool_opts{};
        tool_opts.enable_thinking = 0;
        tool_opts.tools_json      = {
            R"({"type": "function", "function": {"name": "fn_trunc"}})",
            "malformed_tool_spec\n\"quoted\""
        };

        const auto rc = tok.apply_chat_template({u1, a1}, tool_opts);

        /* Every malformed raw_xml_override must parse back as a valid JSON string matching input */
        const std::vector<std::string> raw_cases = {
            tc_trunc.raw_xml_override,
            tc_bare.raw_xml_override,
            tc_raw_ctrl.raw_xml_override,
            tc_unescaped_nl.raw_xml_override,
            tc_ws.raw_xml_override,
        };
        for (size_t i = 0u; i < raw_cases.size(); ++i) {
            const std::string payload = extract_args_payload(rc, i);
            sparkles::JsonValue parsed;
            std::string jerr;
            CHECK(sparkles::JsonParser::parse(payload, parsed, &jerr) && parsed.is_string(),
                  "Track 9D-4: malformed raw_xml_override must be quoted into a valid JSON string");
            CHECK(parsed.sval == raw_cases[i],
                  "Track 9D-4: safely quoted malformed raw_xml_override must round-trip losslessly");
        }

        /* Malformed structured tc.arguments must also parse back as a valid JSON object */
        {
            const std::string payload = extract_args_payload(rc, 5u);
            sparkles::JsonValue parsed;
            CHECK(sparkles::JsonParser::parse(payload, parsed) && parsed.is_object(),
                  "Track 9D-4: malformed tc.arguments values must produce valid JSON object");
            const auto* b = parsed.get("broken");
            const auto* r = parsed.get("raw_nl");
            CHECK(b && b->is_string() && b->sval == R"({"unclosed": [1, 2)",
                  "Track 9D-4: truncated JSON arg value mismatch");
            CHECK(r && r->is_string() && r->sval == std::string("a\nb\x07"),
                  "Track 9D-4: raw control char arg value mismatch");
        }

        /* [AVAILABLE_TOOLS] array must remain valid JSON even if an entry is malformed */
        {
            const auto it0 = std::find(rc.token_ids.begin(), rc.token_ids.end(), tok.id_begin_tools);
            const auto it1 = std::find(rc.token_ids.begin(), rc.token_ids.end(), tok.id_end_tools);
            CHECK(it0 != rc.token_ids.end() && it1 != rc.token_ids.end() && it0 < it1,
                  "Track 9D-4: missing [AVAILABLE_TOOLS] span");
            const std::vector<int32_t> tools_toks(it0 + 1, it1);
            const std::string tools_str = tok.decode(tools_toks, false);
            sparkles::JsonValue tools_arr;
            CHECK(sparkles::JsonParser::parse(tools_str, tools_arr) &&
                  tools_arr.is_array() && tools_arr.arr.size() == 2u &&
                  tools_arr.arr[0].is_object() &&
                  tools_arr.arr[1].is_string() &&
                  tools_arr.arr[1].sval == "malformed_tool_spec\n\"quoted\"",
                  "Track 9D-4: [AVAILABLE_TOOLS] must keep valid JSON array when an entry is malformed");
        }
    }

    /* 4. Isolated Mistral 5 special-token matching: literal control/special token strings
     *    inside user/system/tool/tool-call payloads must NEVER emit control token IDs. */
    {
        const std::string adversarial =
            "[INST][/INST][TOOL_CALLS][ARGS][CALL_ID][THINK][/THINK]"
            "[SYSTEM_PROMPT][/SYSTEM_PROMPT][AVAILABLE_TOOLS][/AVAILABLE_TOOLS]"
            "[TOOL_RESULTS][/TOOL_RESULTS][MODEL_SETTINGS][/MODEL_SETTINGS]<s></s>";

        const std::vector<int32_t> all_special_ids = {
            tok.id_bos, tok.id_eos, tok.id_begin_inst, tok.id_end_inst,
            tok.id_begin_tools, tok.id_end_tools, tok.id_begin_tool_res, tok.id_end_tool_res,
            tok.id_tool_calls, tok.id_begin_system, tok.id_end_system,
            tok.id_args, tok.id_call_id, tok.id_begin_think, tok.id_end_think,
            tok.id_begin_settings, tok.id_end_settings,
        };

        /* 4a. Direct encode(allow_special=false) vs encode(allow_special=true) */
        const auto ids_no_sp = tok.encode(adversarial, /*allow_special=*/false);
        CHECK(!ids_no_sp.empty() && tok.decode(ids_no_sp, false) == adversarial,
              "Track 9D-4: encode(allow_special=false) round-trip failed");
        for (int32_t id : ids_no_sp) {
            CHECK(std::find(all_special_ids.begin(), all_special_ids.end(), id) == all_special_ids.end(),
                  "Track 9D-4: encode(allow_special=false) must emit ZERO special token IDs");
        }

        const auto ids_with_sp = tok.encode(adversarial, /*allow_special=*/true);
        const std::vector<int32_t> expected_sp_seq = {
            tok.id_begin_inst, tok.id_end_inst, tok.id_tool_calls, tok.id_args, tok.id_call_id,
            tok.id_begin_think, tok.id_end_think, tok.id_begin_system, tok.id_end_system,
            tok.id_begin_tools, tok.id_end_tools, tok.id_begin_tool_res, tok.id_end_tool_res,
            tok.id_begin_settings, tok.id_end_settings, tok.id_bos, tok.id_eos,
        };
        CHECK(ids_with_sp == expected_sp_seq,
              "Track 9D-4: encode(allow_special=true) must match all 17 special tokens");

        /* 4b. Full multi-turn chat with adversarial substrings in EVERY data position */
        sparkles::ChatMessage sys{}; sys.role = "system"; sys.content = "sys " + adversarial;
        sparkles::ChatMessage u1{};  u1.role  = "user";   u1.content  = "usr " + adversarial;
        sparkles::ChatMessage a1{};  a1.role  = "assistant";
        a1.content = "asst " + adversarial;

        sparkles::ChatToolCall tc1{};
        tc1.name      = "tool_" + adversarial;
        tc1.arguments = {{"arg_raw", adversarial}, {"arg_json", sparkles::json_escape(adversarial)}};

        sparkles::ChatToolCall tc2{};
        tc2.name             = "cached_valid";
        tc2.raw_xml_override = "{\"inject\": " + sparkles::json_escape(adversarial) + "}";

        sparkles::ChatToolCall tc3{};
        tc3.name             = "cached_malformed";
        tc3.raw_xml_override = "broken " + adversarial + "\n{unclosed";

        a1.tool_calls = {tc1, tc2, tc3};

        sparkles::ChatMessage t1{}; t1.role = "tool"; t1.content = "res " + adversarial;
        sparkles::ChatMessage u2{}; u2.role = "user"; u2.content = "follow-up " + adversarial;

        const auto rc = tok.apply_chat_template({sys, u1, a1, t1, u2}, no_think);
        auto count_id = [&](int32_t tid) -> size_t {
            return (size_t)std::count(rc.token_ids.begin(), rc.token_ids.end(), tid);
        };
        CHECK(count_id(tok.id_bos)            == 1u, "Track 9D-4: unexpected BOS token count");
        CHECK(count_id(tok.id_eos)            == 1u, "Track 9D-4: unexpected EOS token count");
        CHECK(count_id(tok.id_begin_system)   == 1u, "Track 9D-4: unexpected [SYSTEM_PROMPT] token count");
        CHECK(count_id(tok.id_end_system)     == 1u, "Track 9D-4: unexpected [/SYSTEM_PROMPT] token count");
        CHECK(count_id(tok.id_begin_inst)     == 2u, "Track 9D-4: unexpected [INST] token count");
        CHECK(count_id(tok.id_end_inst)       == 2u, "Track 9D-4: unexpected [/INST] token count");
        CHECK(count_id(tok.id_tool_calls)     == 3u, "Track 9D-4: unexpected [TOOL_CALLS] token count");
        CHECK(count_id(tok.id_args)           == 3u, "Track 9D-4: unexpected [ARGS] token count");
        CHECK(count_id(tok.id_begin_tool_res) == 1u, "Track 9D-4: unexpected [TOOL_RESULTS] token count");
        CHECK(count_id(tok.id_end_tool_res)   == 1u, "Track 9D-4: unexpected [/TOOL_RESULTS] token count");
        CHECK(count_id(tok.id_call_id)        == 0u, "Track 9D-4: literal [CALL_ID] hijacked token ID");
        CHECK(count_id(tok.id_begin_think)    == 1u && rc.token_ids.size() >= 2u &&
              rc.token_ids[rc.token_ids.size() - 2u] == tok.id_begin_think,
              "Track 9D-4: literal [THINK] hijacked token ID");
        CHECK(count_id(tok.id_end_think)      == 1u && rc.token_ids.back() == tok.id_end_think,
              "Track 9D-4: literal [/THINK] hijacked token ID");
        CHECK(count_id(tok.id_begin_tools)    == 0u, "Track 9D-4: literal [AVAILABLE_TOOLS] hijacked token ID");
        CHECK(count_id(tok.id_end_tools)      == 0u, "Track 9D-4: literal [/AVAILABLE_TOOLS] hijacked token ID");
        CHECK(count_id(tok.id_begin_settings) == 0u, "Track 9D-4: literal [MODEL_SETTINGS] hijacked token ID");
        CHECK(count_id(tok.id_end_settings)   == 0u, "Track 9D-4: literal [/MODEL_SETTINGS] hijacked token ID");

        /* 4c. HuggingFace tokenizer.json with "model" BEFORE "added_tokens" must still isolate special IDs */
        const std::string hf_dir = tmp_dir + "/hf_order_9d4";
        ::mkdir(hf_dir.c_str(), 0755);
        std::string hf_json = R"({"model":{"vocab":{)";
        hf_json += R"("[INST]":3,"[/INST]":4,"[TOOL_CALLS]":9,"[ARGS]":32,"[THINK]":34,"[/THINK]":35)";
        for (int b = 32; b < 127; ++b) {
            std::string ch(1u, (char)b);
            std::string esc = (b == '"') ? "\\\"" : (b == '\\') ? "\\\\" : ch;
            hf_json += ",\"" + esc + "\":" + std::to_string(100 + b);
        }
        hf_json += R"(}},"added_tokens":[)";
        hf_json += R"({"id":3,"content":"[INST]","special":true},)";
        hf_json += R"({"id":4,"content":"[/INST]","special":true},)";
        hf_json += R"({"id":9,"content":"[TOOL_CALLS]","special":true},)";
        hf_json += R"({"id":32,"content":"[ARGS]","special":true},)";
        hf_json += R"({"id":34,"content":"[THINK]","special":false},)";
        hf_json += R"({"id":35,"content":"[/THINK]","special":false}]})";
        CHECK(write_text(hf_dir + "/tokenizer.json", hf_json), "write hf_order_9d4 tokenizer.json");

        sparkles::M5Tokenizer hf_tok;
        CHECK(hf_tok.load(hf_dir), "load hf_order_9d4 tokenizer.json");
        const auto hf_ids_no_sp = hf_tok.encode("[INST][TOOL_CALLS][ARGS][THINK][/THINK]", false);
        for (int32_t id : hf_ids_no_sp) {
            CHECK(id != 3 && id != 4 && id != 9 && id != 32 && id != 34 && id != 35,
                  "Track 9D-4: HF tokenizer.json with model-before-added_tokens leaked special token ID");
        }
        const auto hf_ids_sp = hf_tok.encode("[INST][TOOL_CALLS][ARGS][THINK][/THINK]", true);
        CHECK((hf_ids_sp == std::vector<int32_t>{3, 9, 32, 34, 35}),
              "Track 9D-4: HF tokenizer.json allow_special=true mismatch");
    }

    std::printf("[PASS] Tekken v15 tool argument replay hardening (JSON escapes, malformed quoting, special-token isolation)\n");
    return 0;
}

int test_tekken_n4_v6_pretokenizer(const std::string& tmp_dir) {
    /* Verify exact _NEMOTRON4_PATTERN (_LOBSTENIZER_V4_REGEX) pre-tokenization parity */
    sparkles::M5Tokenizer tok;
    auto eq = [](const std::vector<std::string_view>& got,
                 const std::vector<std::string_view>& exp) -> bool {
        if (got.size() != exp.size()) return false;
        for (size_t i = 0u; i < got.size(); ++i) {
            if (got[i] != exp[i]) return false;
        }
        return true;
    };

    /* 1. Right-grouped 3-digit numbers: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) */
    CHECK(eq(tok.pretokenize("42"), {"42"}), "2-digit number split");
    CHECK(eq(tok.pretokenize("123"), {"123"}), "3-digit number split");
    CHECK(eq(tok.pretokenize("1234"), {"1", "234"}), "4-digit right-grouped split");
    CHECK(eq(tok.pretokenize("12345"), {"12", "345"}), "5-digit right-grouped split");
    CHECK(eq(tok.pretokenize("123456"), {"123", "456"}), "6-digit right-grouped split");
    CHECK(eq(tok.pretokenize("1234567"), {"1", "234", "567"}), "7-digit right-grouped split");

    /* 2. Contractions (n4-v6 has no (?i:'s|...) suffix: ' attaches to following letters via Branch 1) */
    CHECK(eq(tok.pretokenize("don't I'm"), {"don", "'t", " I", "'m"}), "n4-v6 contraction split");

    /* 3. Multi-space Python indentation (\s+(?!\S) leaves 1 space before next word) */
    CHECK(eq(tok.pretokenize("    def foo(x):"), {"   ", " def", " foo", "(x", "):"}),
          "Python indentation pretokenize mismatch");
    CHECK(eq(tok.pretokenize("    1234"), {"   ", " ", "1", "234"}),
          "Indentation before right-grouped digits mismatch");

    /* 4. Newline runs (\s*[\r\n]+) and punctuation+slash runs ( ?[^\s\p{L}\p{N}]+[\r\n/]*) */
    CHECK(eq(tok.pretokenize("hello   \n  \n  world"), {"hello", "   \n  \n", " ", " world"}),
          "Mixed whitespace/newline run mismatch");
    CHECK(eq(tok.pretokenize("foo!\n/bar"), {"foo", "!\n/", "bar"}),
          "Punctuation + newline + slash run mismatch");

    /* 5. Multilingual Unicode (accented Latin, CJK, Cyrillic, emoji) */
    CHECK(eq(tok.pretokenize("café naïve 你好世界 Привет 🚀!"),
             {"café", " naïve", " 你好世界", " Привет", " 🚀!"}),
          "Multilingual Unicode pretokenize mismatch");

    /* 6. Classic o200k/Tekken pattern auto-detection from tekken.json config.pattern */
    const std::string classic_dir = tmp_dir + "/tok_classic";
    ::mkdir(classic_dir.c_str(), 0755);
    {
        std::ofstream f(classic_dir + "/tekken.json");
        f << R"({
          "config": {
            "default_vocab_size": 1280,
            "default_num_special_tokens": 1000,
            "pattern": "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}"
          },
          "special_tokens": [{"rank":0,"token_str":"<unk>","is_control":true}],
          "vocab": [{"rank":0,"token_bytes":"YQ==","token_str":"a"}]
        })";
    }
    sparkles::M5Tokenizer classic;
    CHECK(classic.load(classic_dir), "classic tekken.json load failed");
    CHECK(!classic.right_group_digits() && classic.allow_contractions(), "classic pattern flags mismatch");
    CHECK(eq(classic.pretokenize("don't 1234"), {"don't", " ", "123", "4"}),
          "classic o200k/Tekken contraction + left-grouped number mismatch");

    std::printf("[PASS] Tekken n4-v6 (_NEMOTRON4_PATTERN) Unicode pre-tokenizer parity\n");
    return 0;
}

int test_vision_cpu_preprocessing() {
    /* Generate a valid 64x48 P6 binary PPM image and run m5_vision_prepare_image_bytes */
    const uint32_t W = 64u, H = 48u;
    std::string ppm = "P6\n64 48\n255\n";
    ppm.reserve(ppm.size() + W * H * 3u);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            ppm.push_back((char)((x * 4u) & 255u));
            ppm.push_back((char)((y * 5u) & 255u));
            ppm.push_back((char)(((x + y) * 2u) & 255u));
        }
    }

    M5ModelConfig cfg{};
    cfg.has_vision_config    = true;
    cfg.vision_patch_size    = 16u;
    cfg.vision_spatial_merge = 2u;

    sparkles::ImageSpanPayload payload1{}, payload2{};
    std::string err;
    CHECK(m5_vision_prepare_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), cfg, payload1, err),
          err.c_str());
    CHECK(m5_vision_prepare_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()), ppm.size(), cfg, payload2, err),
          err.c_str());

    /* 64x48 -> snapped to multiple of 32 -> 64x64 -> 4x4 patches -> 2x2 merged tokens = 4 */
    CHECK(payload1.meta.grid_w == 2u && payload1.meta.grid_h == 2u && payload1.meta.tok_len == 4u,
          "merged grid dimensions mismatch");
    CHECK(payload1.meta.content_hash != 0ull && payload1.meta.content_hash == payload2.meta.content_hash,
          "content_hash must be deterministic");
    const auto* prep = static_cast<const M5PreprocessedImage*>(payload1.backend_data.get());
    CHECK(prep != nullptr && prep->patches_f32.size() == 16u * 3u * 16u * 16u, "patch tensor size mismatch");
    for (float v : prep->patches_f32) {
        CHECK(std::isfinite(v) && v >= -3.0f && v <= 3.5f, "CLIP-normalized pixel out of expected bounds");
    }
    std::printf("[PASS] Wave 3 CPU Pixtral image decoder + CLIP normalizer + spatial merge grid\n");
    return 0;
}

int test_fp64_m5_math_invariants() {
    /* 1. Wide Residual R=3 read + write with learned retention discount */
    const double read_logit[3]  = {0.0, 1.0, -1.0};
    const double write_logit[3] = {0.5, -0.5, 0.0};
    const double ret_logit[3]   = {2.0, 0.0, -2.0};
    auto sig = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    double streams[3] = {1.0, 2.0, 3.0};
    double x_read = 0.0;
    for (int k = 0; k < 3; ++k) x_read += sig(read_logit[k]) * streams[k];
    CHECK(std::fabs(x_read - (0.5 * 1.0 + sig(1.0) * 2.0 + sig(-1.0) * 3.0)) < 1e-12, "Wide read mismatch");

    const double u = 0.75;
    for (int k = 0; k < 3; ++k) {
        const double gamma = 1.0 - 0.1 * sig(-ret_logit[k]);
        CHECK(gamma >= 0.9 && gamma <= 1.0, "retention gamma must stay in [1-max_forget, 1]");
        streams[k] = gamma * streams[k] + (2.0 * sig(write_logit[k])) * u;
    }

    /* 2. Clamped Squared ReLU: relu(16 * tanh(x / 16))^2 */
    auto clamped_relu2 = [](double x, double c) {
        if (x <= 0.0) return 0.0;
        const double y = c * std::tanh(x / c);
        return y * y;
    };
    CHECK(clamped_relu2(-5.0, 16.0) == 0.0, "negative input must be zero");
    CHECK(std::fabs(clamped_relu2(1e6, 16.0) - 256.0) < 1e-9, "large input must saturate at 16^2 = 256");

    /* 3. 3-Householder GDP single-head state invariance:
     * With decay=0 (g=0 -> exp(0)=1), unit vector k, beta=1, the update
     * S <- S + k * (v - k^T S) satisfies k^T S_new == v (exact associative memory write!). */
    const int DK = 4, DV = 4;
    double S[DK][DV]{};
    const double k_vec[DK] = {0.5, 0.5, 0.5, 0.5}; /* unit L2 norm */
    const double v_vec[DV] = {1.5, -0.5, 2.0, 0.25};
    double kv_mem[DV]{};
    for (int d = 0; d < DV; ++d) {
        for (int i = 0; i < DK; ++i) kv_mem[d] += S[i][d] * k_vec[i];
        const double delta = (v_vec[d] - kv_mem[d]) * 1.0; /* beta = 1 */
        for (int i = 0; i < DK; ++i) S[i][d] += k_vec[i] * delta;
    }
    for (int d = 0; d < DV; ++d) {
        double read_back = 0.0;
        for (int i = 0; i < DK; ++i) read_back += k_vec[i] * S[i][d];
        CHECK(std::fabs(read_back - v_vec[d]) < 1e-12, "Householder rank-1 delta rule associative write invariant failed");
    }

    /* 4. MoE router score-space vs logit-space top-k scaling invariant */
    const double logits[4] = {0.2, 1.0, -0.5, 0.8};
    const double bias[4]   = {0.9, 0.0,  0.0, 0.0};
    /* Score space: sigmoid(0.2)+0.9 = 1.4498 beats sigmoid(1.0)=0.7311 */
    CHECK(sig(logits[0]) + bias[0] > sig(logits[1]) + bias[1], "score bias space selection check");
    /* Logit space: 0.2+0.9 = 1.1 beats 1.0, weight is still unbiased sigmoid(logits[i]) */
    CHECK(logits[0] + bias[0] > logits[1] + bias[1], "logit bias space selection check");

    std::printf("[PASS] FP64 M5 math invariants (Wide Residual, Clamped ReLU2, Householder GDP, MoE Router)\n");
    return 0;
}

int test_packed_mxfp4_converted_format(const std::string& tmp_dir) {
    /* Verify Mistral-native packed MXFP4 (`converted.PackMxfp4RoutedExperts: true`) params.json & tensor lookups:
     * - `vision_encoder` holds `projector_gelu_tanh_approximate: true`, `image_token_id`, `adapter_bias`
     * - unprefixed `pre_mm_projector_norm.weight`, `patch_merger.merging_layer.weight`, `vision_language_adapter.*`
     * - `F8_E4M3` linear weights + `F32` `.qscale_weight`, per-expert packed `U8` MXFP4 weights + `U8` scales */
    const std::string rc_dir = tmp_dir + "/m5_packed_mxfp4";
    ::mkdir(rc_dir.c_str(), 0755);
    {
        std::ofstream f(rc_dir + "/params.json");
        f << R"({
          "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
          "n_heads": 16, "n_kv_heads": 1, "vocab_size": 262144,
          "max_position_embeddings": 1048576,
          "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
          "layer_naming_convention": "megatron",
          "squared_relu_tanh_clamp_scale": 16.0,
          "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6, "fp8_kv_cache": true},
          "quantization": {"qformat_weight": "fp8_e4m3", "qscheme_weight": "BLOCK", "use_ue8m0_for_qscales": true},
          "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16,
                  "expert_hidden_dim": 4096, "expert_latent_dim": 768,
                  "router_bias_space": "score"},
          "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64,
                  "conv_kernel_size": 4, "num_householder": 3, "decay": {"lower_bound": null}},
          "vision_encoder": {
            "image_token_id": 10, "hidden_size": 2048, "intermediate_size": 6144,
            "num_hidden_layers": 30, "num_attention_heads": 16, "patch_size": 14,
            "spatial_merge_size": 2, "adapter_bias": false,
            "projector_gelu_tanh_approximate": true
          },
          "converted": {"PackMxfp4RoutedExperts": true}
        })";
    }

    M5ModelConfig cfg{};
    std::string err;
    CHECK(m5_load_config_json(rc_dir, cfg, err), err.c_str());
    CHECK(cfg.variant == M5_VARIANT_NANO, "packed MXFP4 Nano variant mismatch");
    CHECK(cfg.has_vision_config && cfg.projector_gelu_tanh, "vision_encoder.projector_gelu_tanh_approximate must be true");
    CHECK(cfg.image_token_id == 10 && !cfg.projector_bias, "vision_encoder image_token_id/adapter_bias mismatch");
    CHECK(cfg.vision_patch_size == 14u && cfg.vision_num_layers == 30u, "vision_encoder dims mismatch");
    CHECK(cfg.dsa_fp8_kv_cache, "dsa.fp8_kv_cache must parse as true");
    CHECK(cfg.has_quantization_config && cfg.quant_qformat_weight == "fp8_e4m3",
          "quantization.qformat_weight must parse as fp8_e4m3");

    /* Verify canonical zero-flag runtime option defaults */
    M5RuntimeOptions def_opts{};
    CHECK(def_opts.kv_fp8 == -1, "default kv_fp8 must be -1 (auto from params.json)");
    CHECK(def_opts.dense_mode == M5_DENSE_AUTO, "default dense_mode must be M5_DENSE_AUTO");
    CHECK(def_opts.use_mtp && def_opts.mtp_depth == 3u, "default MTP-3 must be enabled");
    CHECK(def_opts.paged_kv && def_opts.use_cuda_graph, "default paged_kv and use_cuda_graph must be enabled");

    /* Write a minimal safetensors shard with unprefixed vision + MXFP8 qscale + packed MXFP4 expert keys */
    std::vector<uint8_t> zeros64(64, 0);
    std::string hdr =
        "{"
        "\"pre_mm_projector_norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,8]},"
        "\"patch_merger.merging_layer.weight\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[8,24]},"
        "\"vision_language_adapter.w_in.weight\":{\"dtype\":\"BF16\",\"shape\":[2,2],\"data_offsets\":[24,32]},"
        "\"vision_encoder.ln_pre.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[32,40]},"
        "\"layers.1.ffn.ffn.w1.weight\":{\"dtype\":\"F8_E4M3\",\"shape\":[1,32],\"data_offsets\":[0,32]},"
        "\"layers.1.ffn.ffn.w1.qscale_weight\":{\"dtype\":\"F32\",\"shape\":[1,1],\"data_offsets\":[32,36]},"
        "\"layers.5.experts.0.w1.weight\":{\"dtype\":\"U8\",\"shape\":[1,16],\"data_offsets\":[36,52]},"
        "\"layers.5.experts.0.w1.weight_scale\":{\"dtype\":\"U8\",\"shape\":[1,1],\"data_offsets\":[52,53]},"
        "\"norm.weight\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[54,62]}"
        "}";
    {
        std::ofstream sf(rc_dir + "/consolidated.safetensors", std::ios::binary);
        const uint64_t hlen = hdr.size();
        sf.write(reinterpret_cast<const char*>(&hlen), 8);
        sf.write(hdr.data(), (std::streamsize)hdr.size());
        sf.write(reinterpret_cast<const char*>(zeros64.data()), (std::streamsize)zeros64.size());
    }

    sparkles::m5::M5SafetensorsReader reader;
    CHECK(reader.open(rc_dir, err), err.c_str());
    CHECK(reader.find_lm("norm.weight") != nullptr, "native text norm lookup failed");
    CHECK(reader.find_vision("multi_modal_projector.norm.weight") == nullptr,
          "projector norm lookup must reject the bare language-model norm");
    CHECK(reader.find_vision("multi_modal_projector.pre_mm_projector_norm.weight") != nullptr,
          "unprefixed pre_mm_projector_norm.weight lookup failed");
    CHECK(reader.find_vision("multi_modal_projector.patch_merger.merging_layer.weight") != nullptr,
          "unprefixed patch_merger.merging_layer.weight lookup failed");
    CHECK(reader.find_vision("multi_modal_projector.w_in.weight") != nullptr,
          "vision_language_adapter.w_in.weight lookup failed");
    CHECK(reader.find_vision("vision_tower.ln_pre.weight") != nullptr,
          "unprefixed vision_encoder.ln_pre.weight lookup failed");
    CHECK(reader.find_lm("layers.1.ffn.ffn.w1.qscale_weight") != nullptr,
          "F32 qscale_weight lookup failed");
    CHECK(reader.has_tensor_suffix(".qscale_weight"),
          "has_tensor_suffix('.qscale_weight') must detect Mistral-native qscale tensors");
    const auto* ew = reader.find_lm("layers.5.experts.0.w1.weight");
    const auto* es = reader.find_lm("layers.5.experts.0.w1.weight_scale");
    CHECK(ew && ew->dtype == sparkles::m5::StDtype::U8 && es && es->dtype == sparkles::m5::StDtype::U8,
          "per-expert packed MXFP4 lookup failed");

    std::printf("[PASS] Mistral-native packed MXFP4 params.json + unprefixed vision + qscale_weight lookup\n");
    return 0;
}

int test_m5_default_min_p_sampling() {
    CHECK(std::fabs((double)M5_DEFAULT_MIN_P - 0.005) < 1e-7,
          "M5_DEFAULT_MIN_P must be 0.005");

    /* 1. Omitted min_p -> receives M5 default 0.005 */
    sparkles::SamplingParams sp{};
    sparkles::proto::SamplingPresenceFlags flags{};
    sp.temperature = 0.7f;
    sparkles::proto::apply_backend_sampling_defaults(sp, flags, M5_DEFAULT_MIN_P);
    CHECK(std::fabs((double)sp.min_p - 0.005) < 1e-7,
          "omitted min_p must default to M5_DEFAULT_MIN_P (0.005)");

    /* 2. Explicit min_p: 0 -> preserved (overrides default) */
    sparkles::SamplingParams sp_zero{};
    sparkles::proto::SamplingPresenceFlags flags_zero{};
    flags_zero.has_min_p = true;
    sp_zero.min_p = 0.0f;
    sparkles::proto::apply_backend_sampling_defaults(sp_zero, flags_zero, M5_DEFAULT_MIN_P);
    CHECK(sp_zero.min_p == 0.0f, "explicit min_p=0 must override backend default");

    /* 3. Explicit custom min_p -> preserved */
    sparkles::SamplingParams sp_custom{};
    sparkles::proto::SamplingPresenceFlags flags_custom{};
    flags_custom.has_min_p = true;
    sp_custom.min_p = 0.05f;
    sparkles::proto::apply_backend_sampling_defaults(sp_custom, flags_custom, M5_DEFAULT_MIN_P);
    CHECK(std::fabs((double)sp_custom.min_p - 0.05) < 1e-7,
          "explicit custom min_p must be preserved");

    /* 4. Other backends with default_min_p == 0.0 -> untouched */
    sparkles::SamplingParams sp_other{};
    sparkles::proto::SamplingPresenceFlags flags_other{};
    sparkles::proto::apply_backend_sampling_defaults(sp_other, flags_other, 0.0f);
    CHECK(sp_other.min_p == 0.0f, "backend with default_min_p=0 must leave min_p=0");

    std::printf("[PASS] M5 production default min_p=0.005 sampling policy\n");
    return 0;
}

int test_m5_svec_validation_and_wide_residual_math(const std::string& tmp_dir) {
    const std::string svec_dir = tmp_dir + "/svec";
    ::mkdir(svec_dir.c_str(), 0755);

    /* 1. M5 Nano (num_layers=44, H=3072) rank-1 & rank-4 FFN+Attn .svec round-trip */
    M5ModelConfig nano_cfg{};
    nano_cfg.variant           = M5_VARIANT_NANO;
    nano_cfg.num_hidden_layers = M5NanoSpec::NUM_LAYERS;
    nano_cfg.hidden_size       = M5NanoSpec::H;

    {
        const uint64_t ffn_mask  = (1ull << 0) | (1ull << 21) | (1ull << 43);
        const uint64_t attn_mask = (1ull << 5) | (1ull << 43);
        const uint32_t rank      = 2u;
        std::vector<uint16_t> ffn_data(3u * rank * M5NanoSpec::H, sparkles::svec_f32_to_bf16_rn(0.0f));
        std::vector<uint16_t> attn_data(2u * rank * M5NanoSpec::H, sparkles::svec_f32_to_bf16_rn(0.0f));
        ffn_data[0] = sparkles::svec_f32_to_bf16_rn(1.0f);
        ffn_data[M5NanoSpec::H + 1u] = sparkles::svec_f32_to_bf16_rn(1.0f);
        attn_data[0] = sparkles::svec_f32_to_bf16_rn(1.0f);

        const std::string p = svec_dir + "/nano_valid.svec";
        std::string err;
        CHECK(sparkles::save_svec_file(p, M5NanoSpec::NUM_LAYERS, M5NanoSpec::H, rank,
                                       ffn_mask, attn_mask, "nano_test", true,
                                       ffn_data, attn_data, &err),
              err.c_str());

        sparkles::SvecFile loaded{};
        CHECK(sparkles::load_svec_file(p, loaded, &err), err.c_str());
        CHECK(m5_validate_svec_for_config(loaded.header, nano_cfg, &err), err.c_str());
        CHECK(loaded.name == "nano_test" && loaded.header.rank == 2u &&
              loaded.header.num_layers == 44u && loaded.header.hidden_size == 3072u,
              "Nano .svec metadata mismatch");

        /* Wrong model dims must fail validation */
        M5ModelConfig flash_cfg{};
        flash_cfg.variant           = M5_VARIANT_FLASH;
        flash_cfg.num_hidden_layers = M5FlashSpec::NUM_LAYERS;
        flash_cfg.hidden_size       = M5FlashSpec::H;
        CHECK(!m5_validate_svec_for_config(loaded.header, flash_cfg, &err),
              "Nano .svec must be rejected for Flash config");

        /* Corrupt 1 byte of payload -> CRC32 must fail */
        std::ifstream ifs(p, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ifs.close();
        raw.back() ^= 0xFFu;
        const std::string p_bad = svec_dir + "/nano_corrupt.svec";
        CHECK(write_file_bytes(p_bad, raw.data(), raw.size()), "write corrupt .svec");
        sparkles::SvecFile bad_loaded{};
        CHECK(!sparkles::load_svec_file(p_bad, bad_loaded, &err), "corrupted CRC32 must fail");
    }

    /* 2. Synthetic dims (num_layers=4, H=64) + Flash dims (num_layers=56, H=5632) */
    {
        M5ModelConfig synth_cfg{};
        synth_cfg.variant           = M5_VARIANT_CUSTOM;
        synth_cfg.num_hidden_layers = 4u;
        synth_cfg.hidden_size       = 64u;

        std::vector<uint16_t> ffn_data(4u * 64u, sparkles::svec_f32_to_bf16_rn(0.0f));
        for (uint32_t l = 0u; l < 4u; ++l) {
            ffn_data[(size_t)l * 64u + l] = sparkles::svec_f32_to_bf16_rn(1.0f);
        }
        const std::string p_syn = svec_dir + "/synth_valid.svec";
        std::string err;
        CHECK(sparkles::save_svec_file(p_syn, 4u, 64u, 1u, 0xFull, 0ull, "synth", true,
                                       ffn_data, {}, &err),
              err.c_str());
        sparkles::SvecFile loaded{};
        CHECK(sparkles::load_svec_file(p_syn, loaded, &err), err.c_str());
        CHECK(m5_validate_svec_for_config(loaded.header, synth_cfg, &err), err.c_str());

        /* Out-of-range layer mask bit must fail header validation */
        sparkles::SvecHeader bad_hdr = loaded.header;
        bad_hdr.ffn_layer_mask = (1ull << 4);
        CHECK(!m5_validate_svec_for_config(bad_hdr, synth_cfg, &err),
              "out-of-range layer mask bit must fail");

        /* Wrong hidden_size with matching num_layers must fail */
        M5ModelConfig wrong_h = synth_cfg;
        wrong_h.hidden_size = 128u;
        CHECK(!m5_validate_svec_for_config(loaded.header, wrong_h, &err),
              "mismatched hidden_size must fail");

        /* Flash dims header check */
        M5ModelConfig flash_cfg{};
        flash_cfg.variant           = M5_VARIANT_FLASH;
        flash_cfg.num_hidden_layers = M5FlashSpec::NUM_LAYERS;
        flash_cfg.hidden_size       = M5FlashSpec::H;
        std::vector<uint16_t> flash_ffn(M5FlashSpec::H, sparkles::svec_f32_to_bf16_rn(0.0f));
        flash_ffn[0] = sparkles::svec_f32_to_bf16_rn(1.0f);
        const std::string p_fl = svec_dir + "/flash_valid.svec";
        CHECK(sparkles::save_svec_file(p_fl, M5FlashSpec::NUM_LAYERS, M5FlashSpec::H, 1u,
                                       (1ull << 55), 0ull, "flash_l55", true,
                                       flash_ffn, {}, &err),
              err.c_str());
        sparkles::SvecFile fl_loaded{};
        CHECK(sparkles::load_svec_file(p_fl, fl_loaded, &err), err.c_str());
        CHECK(m5_validate_svec_for_config(fl_loaded.header, flash_cfg, &err), err.c_str());
    }

    /* 3. Wide-Residual R=3 mean-projected steering invariants */
    {
        constexpr int R = 3;
        constexpr int H = 8;
        const double orig[R][H] = {
            { 1.0, -2.0,  0.5,  3.0, -1.5,  0.25,  2.0, -0.5},
            {-0.5,  1.5,  2.5, -1.0,  0.75, 1.25, -0.5,  1.0},
            { 2.5,  0.5, -1.5,  1.0,  2.25, -0.5,  0.0,  1.0},
        };
        /* Orthonormal rank-2 basis U[0], U[1] */
        const double U[2][H] = {
            {0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0},
            {0.0, 0.0, 0.0, 0.0, 0.5, -0.5, 0.5, -0.5},
        };

        auto apply_steer = [&](double dst[R][H], int rank, double proj, double add) {
            double h_mean[H]{};
            for (int i = 0; i < H; ++i) {
                h_mean[i] = (orig[0][i] + orig[1][i] + orig[2][i]) / 3.0;
            }
            double delta[H]{};
            for (int k = 0; k < rank; ++k) {
                double dot = 0.0;
                for (int i = 0; i < H; ++i) dot += h_mean[i] * U[k][i];
                const double coeff = add - proj * dot;
                for (int i = 0; i < H; ++i) delta[i] += coeff * U[k][i];
            }
            for (int r = 0; r < R; ++r) {
                for (int i = 0; i < H; ++i) dst[r][i] = orig[r][i] + delta[i];
            }
        };

        /* 3a. Zero scales => bit-exact identity */
        double s_zero[R][H]{};
        apply_steer(s_zero, 2, 0.0, 0.0);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < H; ++i)
                CHECK(s_zero[r][i] == orig[r][i], "zero-scale steering must be bit-identical");

        /* 3b. proj=1.0, add=0.0 on rank-2 orthonormal subspace => exact ablation + diff preservation */
        double s_proj[R][H]{};
        apply_steer(s_proj, 2, 1.0, 0.0);
        for (int k = 0; k < 2; ++k) {
            double dot_after = 0.0;
            for (int i = 0; i < H; ++i) {
                const double hm = (s_proj[0][i] + s_proj[1][i] + s_proj[2][i]) / 3.0;
                dot_after += hm * U[k][i];
            }
            CHECK(std::fabs(dot_after) < 1e-12, "proj=1.0 must completely ablate subspace projection of h_mean");
        }
        for (int r = 1; r < R; ++r) {
            for (int i = 0; i < H; ++i) {
                const double d_orig = orig[r][i] - orig[0][i];
                const double d_new  = s_proj[r][i] - s_proj[0][i];
                CHECK(std::fabs(d_new - d_orig) < 1e-12, "inter-stream differences must be preserved");
            }
        }

        /* 3c. proj=0.0, add=2.5 on rank-1 => exact mean shift by +2.5 * U[0] */
        double s_add[R][H]{};
        apply_steer(s_add, 1, 0.0, 2.5);
        for (int i = 0; i < H; ++i) {
            const double hm0 = (orig[0][i] + orig[1][i] + orig[2][i]) / 3.0;
            const double hm1 = (s_add[0][i] + s_add[1][i] + s_add[2][i]) / 3.0;
            CHECK(std::fabs((hm1 - hm0) - 2.5 * U[0][i]) < 1e-12,
                  "additive steering must shift h_mean by exact add_scale * U");
        }
    }

    std::printf("[PASS] M5 .svec header/dimension validation (Nano/Flash/Synth) + Wide Residual steering math\n");
    return 0;
}

int test_m5_protocol_hardening(const std::string& tmp_dir) {
    const std::string tok_dir = tmp_dir + "/tekken_hardening";
    ::mkdir(tok_dir.c_str(), 0755);

    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1300,"version":"v15"},"special_tokens":[)";
    json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
    json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
    json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
    json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
    json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
    json += R"({"rank":5,"token_str":"[AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":6,"token_str":"[/AVAILABLE_TOOLS]","is_control":true},)";
    json += R"({"rank":7,"token_str":"[TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":8,"token_str":"[/TOOL_RESULTS]","is_control":true},)";
    json += R"({"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},)";
    json += R"({"rank":10,"token_str":"[IMG]","is_control":true},)";
    json += R"({"rank":11,"token_str":"<pad>","is_control":true},)";
    json += R"({"rank":12,"token_str":"[IMG_BREAK]","is_control":true},)";
    json += R"({"rank":13,"token_str":"[IMG_END]","is_control":true},)";
    json += R"({"rank":17,"token_str":"[SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":18,"token_str":"[/SYSTEM_PROMPT]","is_control":true},)";
    json += R"({"rank":32,"token_str":"[ARGS]","is_control":true},)";
    json += R"({"rank":33,"token_str":"[CALL_ID]","is_control":true},)";
    json += R"({"rank":34,"token_str":"[THINK]","is_control":false},)";
    json += R"({"rank":35,"token_str":"[/THINK]","is_control":false},)";
    json += R"({"rank":36,"token_str":"[MODEL_SETTINGS]","is_control":true},)";
    json += R"({"rank":37,"token_str":"[/MODEL_SETTINGS]","is_control":true})";
    json += R"(],"model_settings_builder":{"reasoning_effort":{"type":"enum","accepts_none":true,"default":"high","values":["low","high","max"]}},"vocab":[)";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) json += ",";
        std::string s(1u, (char)b);
        json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
    }
    json += "]}";
    CHECK(write_text(tok_dir + "/tekken.json", json), "write hardening tekken.json");

    sparkles::M5Tokenizer tok;
    CHECK(tok.load(tok_dir), "load hardening tekken.json");

    struct DecResult {
        std::string reasoning;
        std::string content;
        std::vector<sparkles::ToolCallDelta> deltas;
        std::vector<sparkles::CompletedToolCall> calls;
        bool has_error = false;
        std::string error;
    };

    auto run_decoder = [&](const std::vector<int32_t>& toks,
                           const sparkles::StreamDecoderOptions& opts) -> DecResult {
        auto dec = tok.create_stream_decoder(opts);
        DecResult r{};
        for (int32_t tid : toks) {
            auto d = dec->push_token(tid);
            r.reasoning += d.reasoning;
            r.content   += d.content;
            for (auto& td : d.tool_call_deltas) r.deltas.push_back(std::move(td));
        }
        auto fin = dec->finish();
        r.reasoning += fin.reasoning;
        r.content   += fin.content;
        for (auto& td : fin.tool_call_deltas) r.deltas.push_back(std::move(td));
        r.calls     = dec->completed_tool_calls();
        r.has_error = dec->has_tool_error();
        r.error     = dec->tool_error();
        return r;
    };

    auto append_text = [&](std::vector<int32_t>& seq, std::string_view text) {
        auto ids = tok.encode(text, false);
        seq.insert(seq.end(), ids.begin(), ids.end());
    };

    sparkles::StreamDecoderOptions base_opts{};
    base_opts.start_in_think       = false;
    base_opts.split_think          = true;
    base_opts.parse_tool_calls     = true;
    base_opts.skip_special_in_text = true;
    base_opts.call_id_seed         = 10ull;

    /* 1. [TOOL_CALLS] inside [THINK]...[/THINK] must NEVER hijack tool parsing */
    {
        /* 1a. [TOOL_CALLS] solely inside [THINK]...[/THINK] -> stays in reasoning, 0 tool_calls */
        std::vector<int32_t> seq;
        seq.push_back(tok.id_begin_think);
        append_text(seq, "considering ");
        seq.push_back(tok.id_tool_calls);
        append_text(seq, "fake_tool");
        seq.push_back(tok.id_args);
        append_text(seq, R"({"x":1})");
        seq.push_back(tok.id_end_think);
        append_text(seq, "Plain answer.");

        const DecResult r_skip = run_decoder(seq, base_opts);
        CHECK(!r_skip.has_error && r_skip.calls.empty() && r_skip.deltas.empty(),
              "[TOOL_CALLS] inside [THINK] must not emit tool_calls or tool_error");
        CHECK(r_skip.reasoning == R"(considering fake_tool{"x":1})",
              "[TOOL_CALLS] inside [THINK] must keep body in reasoning without structural leak");
        CHECK(r_skip.content == "Plain answer.",
              "content after [/THINK] mismatch when [TOOL_CALLS] appeared inside [THINK]");

        sparkles::StreamDecoderOptions keep_sp = base_opts;
        keep_sp.skip_special_in_text = false;
        const DecResult r_keep = run_decoder(seq, keep_sp);
        CHECK(!r_keep.has_error && r_keep.calls.empty() && r_keep.deltas.empty(),
              "[TOOL_CALLS] inside [THINK] (skip_special=false) must emit 0 tool_calls");
        CHECK(r_keep.reasoning == R"(considering [TOOL_CALLS]fake_tool[ARGS]{"x":1})",
              "skip_special=false reasoning must retain literal markers inside [THINK]");
        CHECK(r_keep.content == "Plain answer.", "skip_special=false content mismatch");

        /* 1b. [TOOL_CALLS] inside [THINK]...[/THINK] followed by REAL [TOOL_CALLS] after [/THINK] */
        std::vector<int32_t> seq_real;
        seq_real.push_back(tok.id_begin_think);
        append_text(seq_real, "maybe ");
        seq_real.push_back(tok.id_tool_calls);
        append_text(seq_real, "fake_fn");
        seq_real.push_back(tok.id_args);
        append_text(seq_real, R"({"fake":true})");
        seq_real.push_back(tok.id_end_think);
        append_text(seq_real, "Now calling.");
        seq_real.push_back(tok.id_tool_calls);
        append_text(seq_real, "real_fn");
        seq_real.push_back(tok.id_args);
        append_text(seq_real, R"({"city":"Tokyo"})");

        /* Verify both token-by-token streaming deltas and final completed_tool_calls() */
        const DecResult r_real = run_decoder(seq_real, base_opts);
        CHECK(!r_real.has_error && r_real.calls.size() == 1u && r_real.deltas.size() == 1u,
              "real [TOOL_CALLS] after [/THINK] must parse cleanly (exactly 1 tool call)");
        CHECK(r_real.reasoning == R"(maybe fake_fn{"fake":true})",
              "reasoning before real tool call mismatch");
        CHECK(r_real.content == "Now calling.", "content before real tool call mismatch");
        CHECK(r_real.calls[0].name == "real_fn" &&
              r_real.calls[0].id == "call_10_0" &&
              r_real.calls[0].arguments_json == R"({"city":"Tokyo"})" &&
              r_real.deltas[0].name == "real_fn" &&
              r_real.deltas[0].id == "call_10_0" &&
              r_real.deltas[0].arguments_delta == R"({"city":"Tokyo"})",
              "real [TOOL_CALLS] after [/THINK] parsed payload mismatch");

        /* Verify visible key strips [TOOL_CALLS] inside [THINK] and preserves real one after [/THINK] */
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Check";
        sparkles::ChatTemplateOptions no_think{}; no_think.enable_thinking = 0;
        const auto rc_t1 = tok.apply_chat_template({u1}, no_think);
        std::vector<int32_t> gen_with_eos = seq_real;
        gen_with_eos.push_back(tok.id_eos);
        const std::string vis_t1 = tok.build_completed_turn_visible_key(
            rc_t1.visible_prefix_before_gen, gen_with_eos, false);
        sparkles::ChatMessage a1{}; a1.role = "assistant"; a1.content = "Now calling.";
        sparkles::ChatToolCall tc_rep{};
        tc_rep.id = r_real.calls[0].id;
        tc_rep.name = r_real.calls[0].name;
        tc_rep.raw_xml_override = r_real.calls[0].raw_xml_body;
        a1.tool_calls = {tc_rep};
        const auto rc_t2 = tok.apply_chat_template({u1, a1}, no_think);
        CHECK(rc_t2.visible_bytes == vis_t1,
              "visible_bytes must match Turn-1 visible key when fake [TOOL_CALLS] appeared inside [THINK]");

        /* 1c. Unclosed [THINK] hitting finish() with [TOOL_CALLS] inside */
        std::vector<int32_t> seq_unclosed;
        seq_unclosed.push_back(tok.id_begin_think);
        seq_unclosed.push_back(tok.id_tool_calls);
        append_text(seq_unclosed, "ghost");
        seq_unclosed.push_back(tok.id_args);
        append_text(seq_unclosed, R"({"a":1})");
        const DecResult r_unclosed = run_decoder(seq_unclosed, base_opts);
        CHECK(!r_unclosed.has_error && r_unclosed.calls.empty() && r_unclosed.content.empty() &&
              r_unclosed.reasoning == R"(ghost{"a":1})",
              "unclosed [THINK] with [TOOL_CALLS] inside must stay in reasoning with 0 tool_calls");

        /* 1d. Tool call followed by [THINK]...[/THINK] followed by second tool call */
        std::vector<int32_t> seq_interleaved;
        seq_interleaved.push_back(tok.id_tool_calls);
        append_text(seq_interleaved, "fn1");
        seq_interleaved.push_back(tok.id_args);
        append_text(seq_interleaved, R"({"a":1})");
        seq_interleaved.push_back(tok.id_begin_think);
        append_text(seq_interleaved, "recheck");
        seq_interleaved.push_back(tok.id_end_think);
        seq_interleaved.push_back(tok.id_tool_calls);
        append_text(seq_interleaved, "fn2");
        seq_interleaved.push_back(tok.id_args);
        append_text(seq_interleaved, R"({"b":2})");
        const DecResult r_inter = run_decoder(seq_interleaved, base_opts);
        CHECK(!r_inter.has_error && r_inter.calls.size() == 2u &&
              r_inter.calls[0].name == "fn1" && r_inter.calls[1].name == "fn2" &&
              r_inter.reasoning == "recheck" && r_inter.content.empty(),
              "interleaved tool_call -> [THINK]...[/THINK] -> tool_call mismatch");
    }

    /* 2. Strict JsonParser::parse && is_object() validation + graceful plain-content fallback */
    {
        const std::vector<std::string> invalid_args_cases = {
            R"({"a": 1)",       /* truncated object */
            "not-json",         /* bare invalid text */
            "",                 /* empty args */
            R"({"a":1} extra)", /* trailing garbage */
            "[1, 2]",           /* JSON array (non-object) */
            R"("str")",         /* JSON string scalar */
            "42",               /* JSON number scalar */
            "null",             /* JSON null */
            "true",             /* JSON bool */
        };
        for (const auto& bad_args : invalid_args_cases) {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "my_fn");
            seq.push_back(tok.id_args);
            append_text(seq, bad_args);
            const DecResult r = run_decoder(seq, base_opts);
            CHECK(!r.has_error && r.calls.empty() && r.deltas.empty(),
                  "malformed/non-object [ARGS] must emit ZERO tool_calls and ZERO tool_error");
            CHECK(r.content == ("my_fn" + bad_args),
                  "malformed/non-object [ARGS] must fall back to plain assistant content");
            CHECK(r.content.find("[TOOL_CALLS]") == std::string::npos &&
                  r.content.find("[ARGS]") == std::string::npos,
                  "fallback content must not leak structural control markers when skip_special=true");
        }

        /* Empty tool name with valid JSON object must also fall back */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            seq.push_back(tok.id_args);
            append_text(seq, R"({"a":1})");
            const DecResult r = run_decoder(seq, base_opts);
            CHECK(!r.has_error && r.calls.empty() && r.content == R"({"a":1})",
                  "empty tool name must fall back to plain assistant content");
        }

        /* Malformed [TOOL_CALLS] without [ARGS] (not a valid JSON array) falls back cleanly */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "not-json");
            const DecResult r = run_decoder(seq, base_opts);
            CHECK(!r.has_error && r.calls.empty() && r.content == "not-json",
                  "malformed [TOOL_CALLS] without [ARGS] must fall back to plain content");
        }

        /* Valid empty {} and nested UTF-8 {"key":"val",...} still emit tool_calls cleanly */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "ping");
            seq.push_back(tok.id_args);
            append_text(seq, "{}");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "search");
            seq.push_back(tok.id_args);
            append_text(seq, R"({"key": "val", "nested": {"arr": [1, 2, "café 日本語 🚀"]}})");

            const DecResult r = run_decoder(seq, base_opts);
            CHECK(!r.has_error && r.content.empty() && r.calls.size() == 2u && r.deltas.size() == 2u,
                  "valid {} and nested UTF-8 tool calls must emit cleanly");
            CHECK(r.calls[0].name == "ping" && r.calls[0].arguments_json == "{}" &&
                  r.calls[0].raw_xml_body == "{}",
                  "empty {} tool call mismatch");
            CHECK(r.calls[1].name == "search" &&
                  r.calls[1].arguments_json == R"({"key":"val","nested":{"arr":[1,2,"café 日本語 🚀"]}})" &&
                  r.calls[1].raw_xml_body == R"({"key": "val", "nested": {"arr": [1, 2, "café 日本語 🚀"]}})",
                  "nested UTF-8 tool call mismatch");
        }

        /* Mixed malformed/non-object and valid tool calls in the SAME turn */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "bad1");
            seq.push_back(tok.id_args);
            append_text(seq, R"({"a": 1)");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "good1");
            seq.push_back(tok.id_args);
            append_text(seq, "{}");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "bad2");
            seq.push_back(tok.id_args);
            append_text(seq, "[1, 2]");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "good2");
            seq.push_back(tok.id_args);
            append_text(seq, R"({"key":"val"})");

            const DecResult r = run_decoder(seq, base_opts);
            CHECK(!r.has_error && r.calls.size() == 2u && r.deltas.size() == 2u,
                  "mixed turn must emit only the 2 valid tool calls");
            CHECK(r.calls[0].index == 0u && r.calls[0].id == "call_10_0" &&
                  r.calls[0].name == "good1" && r.calls[0].arguments_json == "{}",
                  "mixed turn first valid tool call mismatch");
            CHECK(r.calls[1].index == 1u && r.calls[1].id == "call_10_1" &&
                  r.calls[1].name == "good2" && r.calls[1].arguments_json == R"({"key":"val"})",
                  "mixed turn second valid tool call mismatch");
            CHECK(r.content == R"(bad1{"a": 1bad2[1, 2])",
                  "mixed turn invalid entries must fall back to plain assistant content");
        }

        /* Legacy JSON array format: non-object & malformed arguments rejected with plain fallback */
        {
            const std::vector<std::string> bad_arr_cases = {
                R"([{"name":"bad","arguments":[1,2]}])",
                R"([{"name":"bad","arguments":"{\"a\":1"}])",
                R"([{"name":"bad","arguments":"\"str\""}])",
                R"([{"name":"bad","arguments":42}])",
                R"([{"name":"bad","arguments":null}])",
            };
            for (const auto& payload : bad_arr_cases) {
                std::vector<int32_t> seq;
                seq.push_back(tok.id_tool_calls);
                append_text(seq, payload);
                const DecResult r = run_decoder(seq, base_opts);
                CHECK(!r.has_error && r.calls.empty() && r.content == payload,
                      "legacy JSON array with invalid/non-object arguments must fall back to plain content");
            }

            /* Mixed valid + invalid inside one legacy JSON array */
            std::vector<int32_t> seq_mix;
            seq_mix.push_back(tok.id_tool_calls);
            append_text(seq_mix, R"([{"name":"good","arguments":{"k":"v"}},{"name":"bad","arguments":[1,2]}])");
            const DecResult r_mix = run_decoder(seq_mix, base_opts);
            CHECK(!r_mix.has_error && r_mix.calls.size() == 1u &&
                  r_mix.calls[0].name == "good" && r_mix.calls[0].arguments_json == R"({"k":"v"})" &&
                  r_mix.content == R"({"name":"bad","arguments":[1,2]})",
                  "legacy JSON array mixed valid+invalid handling mismatch");
        }
    }

    /* 3. Empty non-tool assistant-turn normalization & multi-turn tool replay parity */
    {
        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Hi";
        sparkles::ChatMessage a_empty{}; a_empty.role = "assistant"; a_empty.content = "";
        sparkles::ChatMessage u2{}; u2.role = "user"; u2.content = "Next";

        /* 3a. Empty non-tool assistant turn under default thinking & enable_thinking=0 */
        const auto rc_def = tok.apply_chat_template({u1, a_empty, u2}, sparkles::ChatTemplateOptions{});
        CHECK(tok.decode(rc_def.token_ids, false) ==
              R"(<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]</s>[INST]Next[/INST])",
              "empty non-tool assistant turn default V15 render mismatch");
        CHECK(rc_def.turn_token_offsets.size() == 2u &&
              rc_def.turn_token_offsets[0] > 1u &&
              rc_def.turn_token_offsets[1] == rc_def.turn_token_offsets[0] + 1u,
              "empty assistant turn offsets must be strictly monotonic across </s>");

        sparkles::ChatTemplateOptions no_think{};
        no_think.enable_thinking = 0;
        const auto rc_nt = tok.apply_chat_template({u1, a_empty, u2}, no_think);
        CHECK(tok.decode(rc_nt.token_ids, false) == "<s>[INST]Hi[/INST]</s>[INST]Next[/INST][THINK][/THINK]",
              "empty non-tool assistant turn with enable_thinking=0 mismatch");

        const auto rc_trail = tok.apply_chat_template({u1, a_empty}, no_think);
        CHECK(tok.decode(rc_trail.token_ids, false) == "<s>[INST]Hi[/INST]</s>",
              "trailing empty assistant turn with enable_thinking=0 must not append [THINK][/THINK]");

        /* 3b. Reasoning-only assistant turn: preserve_thinking=true vs false & visible_bytes isolation */
        sparkles::ChatMessage a_think_a{};
        a_think_a.role = "assistant";
        a_think_a.has_reasoning = true;
        a_think_a.reasoning_content = "plan A";
        sparkles::ChatMessage a_think_b = a_think_a;
        a_think_b.reasoning_content = "plan B";

        sparkles::ChatTemplateOptions keep_t{}; keep_t.enable_thinking = 0; keep_t.preserve_thinking = true;
        sparkles::ChatTemplateOptions drop_t{}; drop_t.enable_thinking = 0; drop_t.preserve_thinking = false;

        const auto rc_ta = tok.apply_chat_template({u1, a_think_a, u2}, keep_t);
        const auto rc_tb = tok.apply_chat_template({u1, a_think_b, u2}, keep_t);
        const auto rc_drop = tok.apply_chat_template({u1, a_think_a, u2}, drop_t);
        CHECK(tok.decode(rc_ta.token_ids, false) ==
              "<s>[INST]Hi[/INST][THINK]plan A[/THINK]</s>[INST]Next[/INST][THINK][/THINK]",
              "reasoning-only assistant turn preserve_thinking=true mismatch");
        CHECK(tok.decode(rc_drop.token_ids, false) ==
              "<s>[INST]Hi[/INST]</s>[INST]Next[/INST][THINK][/THINK]",
              "reasoning-only assistant turn preserve_thinking=false must strip [THINK] cleanly");
        CHECK(rc_ta.visible_bytes != rc_tb.visible_bytes,
              "different replayed reasoning_content must never alias on visible_bytes");
        CHECK(rc_drop.visible_bytes != rc_nt.visible_bytes,
              "preserve_thinking=false stripped reasoning must not alias omitted-reasoning visible_bytes");

        /* Omitted-reasoning empty assistant replay matches Turn-1 reasoning-only visible key */
        const auto rc_u1_nt = tok.apply_chat_template({u1}, no_think);
        std::vector<int32_t> think_only_gen = {tok.id_begin_think};
        append_text(think_only_gen, "plan A");
        think_only_gen.push_back(tok.id_end_think);
        think_only_gen.push_back(tok.id_eos);
        const std::string vis_think_only = tok.build_completed_turn_visible_key(
            rc_u1_nt.visible_prefix_before_gen, think_only_gen, false);
        CHECK(rc_trail.visible_bytes == vis_think_only,
              "empty non-tool assistant replay visible_bytes must match reasoning-only completed turn");

        /* 3c. Assistant message with TEXT parts (empty content) renders identically to content */
        sparkles::ChatMessage a_parts{}; a_parts.role = "assistant";
        sparkles::ChatContentPart tp{}; tp.kind = sparkles::ChatContentPart::Kind::TEXT; tp.text = "From parts";
        a_parts.parts = {tp};
        sparkles::ChatMessage a_plain{}; a_plain.role = "assistant"; a_plain.content = "From parts";
        const auto rc_parts = tok.apply_chat_template({u1, a_parts, u2}, no_think);
        const auto rc_plain = tok.apply_chat_template({u1, a_plain, u2}, no_think);
        CHECK(rc_parts.token_ids == rc_plain.token_ids && rc_parts.visible_bytes == rc_plain.visible_bytes,
              "assistant TEXT parts fallback must match plain assistant content");

        /* 3d. Multi-turn payment-recovery-style tool replay parity */
        sparkles::ChatMessage sys{}; sys.role = "system"; sys.content = "Recover payments.";
        sparkles::ChatMessage pu1{}; pu1.role = "user"; pu1.content = "Check INV-A and INV-B.";
        sparkles::ChatMessage pa1{}; pa1.role = "assistant";
        pa1.has_reasoning = true; pa1.reasoning_content = "Inspect both invoices.";
        sparkles::ChatToolCall ptc1{}; ptc1.id = "call_1_0"; ptc1.name = "get_invoice";
        ptc1.arguments = {{"id", "\"INV-A\""}};
        sparkles::ChatToolCall ptc2{}; ptc2.id = "call_1_1"; ptc2.name = "get_invoice";
        ptc2.arguments = {{"id", "\"INV-B\""}};
        pa1.tool_calls = {ptc1, ptc2};
        sparkles::ChatMessage pt1{}; pt1.role = "tool"; pt1.tool_call_id = "call_1_0"; pt1.content = R"({"status":"pending"})";
        sparkles::ChatMessage pt2{}; pt2.role = "tool"; pt2.tool_call_id = "call_1_1"; pt2.content = R"({"status":"pending"})";

        sparkles::ChatTemplateOptions pr_opts{};
        pr_opts.reasoning_effort = "low";
        pr_opts.tools_json = {R"({"type": "function", "function": {"name": "get_invoice"}})"};
        const auto rc_pr = tok.apply_chat_template({sys, pu1, pa1, pt1, pt2}, pr_opts);
        const std::string expected_pr =
            R"(<s>[SYSTEM_PROMPT]Recover payments.[/SYSTEM_PROMPT])"
            R"([AVAILABLE_TOOLS][{"type": "function", "function": {"name": "get_invoice"}}][/AVAILABLE_TOOLS])"
            R"([MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS])"
            R"([INST]Check INV-A and INV-B.[/INST])"
            R"([THINK]Inspect both invoices.[/THINK])"
            R"([TOOL_CALLS]get_invoice[ARGS]{"id": "INV-A"}[TOOL_CALLS]get_invoice[ARGS]{"id": "INV-B"}</s>)"
            R"([TOOL_RESULTS]{"status":"pending"}[/TOOL_RESULTS])"
            R"([TOOL_RESULTS]{"status":"pending"}[/TOOL_RESULTS])";
        CHECK(tok.decode(rc_pr.token_ids, false) == expected_pr,
              "multi-turn tool replay V15 exact parity mismatch");
        CHECK(std::find(rc_pr.token_ids.begin(), rc_pr.token_ids.end(), tok.id_call_id) == rc_pr.token_ids.end(),
              "multi-turn tool replay must never emit deprecated [CALL_ID]");
    }

    /* 4. Collision-free tool_call.id across consecutive multi-tool turns (call_<seed>_<index>) */
    {
        std::set<std::string> seen_ids;
        for (uint64_t seed = 1ull; seed <= 3ull; ++seed) {
            sparkles::StreamDecoderOptions o = base_opts;
            o.call_id_seed = seed;
            std::vector<int32_t> seq;
            if (seed <= 2ull) {
                /* Native V15 multi-tool turn */
                seq.push_back(tok.id_tool_calls);
                append_text(seq, "tool_a");
                seq.push_back(tok.id_args);
                append_text(seq, R"({"step":1})");
                seq.push_back(tok.id_tool_calls);
                append_text(seq, "tool_b");
                seq.push_back(tok.id_args);
                append_text(seq, R"({"step":2})");
            } else {
                /* Legacy JSON array multi-tool turn */
                seq.push_back(tok.id_tool_calls);
                append_text(seq, R"([{"name":"tool_a","arguments":{"step":1}},{"name":"tool_b","arguments":{"step":2}}])");
            }
            const DecResult r = run_decoder(seq, o);
            CHECK(!r.has_error && r.calls.size() == 2u, "consecutive multi-tool turn parse failed");
            const std::string exp0 = "call_" + std::to_string(seed) + "_0";
            const std::string exp1 = "call_" + std::to_string(seed) + "_1";
            CHECK(r.calls[0].id == exp0 && r.calls[1].id == exp1 &&
                  r.deltas[0].id == exp0 && r.deltas[1].id == exp1,
                  "collision-free tool_call.id format must be call_<seed>_<index>");
            CHECK(seen_ids.insert(r.calls[0].id).second && seen_ids.insert(r.calls[1].id).second,
                  "tool_call.id collided across consecutive turns");
        }
        CHECK(seen_ids.size() == 6u, "expected 6 unique tool_call IDs across 3 consecutive 2-tool turns");
    }

    std::printf("[PASS] M5 protocol hardening ([TOOL_CALLS] in [THINK], JSON object validation, empty-turn norm, collision-free IDs)\n");
    return 0;
}

int test_m5_completion_bos_and_tool_arg_type_guard(const std::string& tmp_dir) {
    const std::string tok_dir = tmp_dir + "/tekken_polish";
    ::mkdir(tok_dir.c_str(), 0755);

    std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1300,"version":"v15"},"special_tokens":[)";
    json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
    json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
    json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
    json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
    json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
    json += R"({"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},)";
    json += R"({"rank":32,"token_str":"[ARGS]","is_control":true},)";
    json += R"({"rank":34,"token_str":"[THINK]","is_control":false},)";
    json += R"({"rank":35,"token_str":"[/THINK]","is_control":false})";
    json += R"(],"vocab":[)";

    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    for (int b = 0; b < 256; ++b) {
        if (b > 0) json += ",";
        std::string s(1u, (char)b);
        json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
    }
    json += "]}";
    CHECK(write_text(tok_dir + "/tekken.json", json), "write polish tekken.json");

    sparkles::M5Tokenizer tok;
    CHECK(tok.load(tok_dir), "load polish tekken.json");

    /* 1. format_m5_tool_arg_value_json primitive-looking string guard vs real JSON primitives */
    {
        const std::vector<std::pair<std::string, std::string>> string_cases = {
            {"123",              R"("123")"},
            {"true",             R"("true")"},
            {"false",            R"("false")"},
            {"null",             R"("null")"},
            {"3.14",             R"("3.14")"},
            {"{}",               R"("{}")"},
            {"[]",               R"("[]")"},
            {"hello \"world\"",  R"("hello \"world\"")"},
            {"\"already\"",      R"("\"already\"")"},
            {"café\n日本語",      "\"café\\n日本語\""},
        };
        for (const auto& sc : string_cases) {
            /* Explicit string-typed overload (force_string=true) */
            const std::string got_forced = sparkles::format_m5_tool_arg_value_json(sc.first, /*force_string=*/true);
            CHECK(got_forced == sc.second, "force_string=true must keep primitive-looking string JSON-quoted");

            /* JSON-quoted string passed through single-arg formatter (as from server preserve_json_strings=true) */
            const std::string got_quoted = sparkles::format_m5_tool_arg_value_json(sc.second);
            CHECK(got_quoted == sc.second, "JSON-quoted primitive-looking string must remain JSON-quoted");
        }

        /* Whitespace-padded raw strings looking like primitives must NOT be trimmed/coerced */
        CHECK(sparkles::format_m5_tool_arg_value_json(" 123") == R"(" 123")", "leading-space number stays string");
        CHECK(sparkles::format_m5_tool_arg_value_json("123 ") == R"("123 ")", "trailing-space number stays string");
        CHECK(sparkles::format_m5_tool_arg_value_json(" true ") == R"(" true ")", "padded bool stays string");
        CHECK(sparkles::format_m5_tool_arg_value_json("\nnull\n") == R"("\nnull\n")", "newline-padded null stays string");
        CHECK(sparkles::format_m5_tool_arg_value_json(" {} ") == R"(" {} ")", "padded object stays string");
        CHECK(sparkles::format_m5_tool_arg_value_json(" [] ") == R"(" [] ")", "padded array stays string");

        /* Normal bare string with quotes/escapes/UTF-8 */
        CHECK(sparkles::format_m5_tool_arg_value_json("hello \"world\"") == R"("hello \"world\"")",
              "bare string with quotes must be escaped");
        CHECK(sparkles::format_m5_tool_arg_value_json("café\t日本語") == "\"café\\t日本語\"",
              "bare UTF-8 string with tab must be escaped with ensure_ascii=False");

        /* Genuine non-string JSON values must stay unquoted primitives / containers */
        CHECK(sparkles::format_m5_tool_arg_value_json("123") == "123", "real JSON int");
        CHECK(sparkles::format_m5_tool_arg_value_json("3.14") == "3.14", "real JSON float");
        CHECK(sparkles::format_m5_tool_arg_value_json("true") == "true", "real JSON true");
        CHECK(sparkles::format_m5_tool_arg_value_json("false") == "false", "real JSON false");
        CHECK(sparkles::format_m5_tool_arg_value_json("null") == "null", "real JSON null");
        CHECK(sparkles::format_m5_tool_arg_value_json("{}") == "{}", "real JSON empty object");
        CHECK(sparkles::format_m5_tool_arg_value_json("[]") == "[]", "real JSON empty array");
        CHECK(sparkles::format_m5_tool_arg_value_json(R"({"a":1,"b":[2,3]})") == R"({"a": 1, "b": [2, 3]})",
              "real JSON nested object/array canonical spacing");
    }

    /* 2. End-to-end ToolReplayCache-miss apply_chat_template replay with OpenAI JSON args */
    {
        const std::string openai_args_json =
            R"({"s_num":"123","s_true":"true","s_false":"false","s_null":"null","s_pi":"3.14","s_obj":"{}","s_arr":"[]","s_quotes":"hello \"world\"","s_inner_q":"\"already\"","s_utf8":"café\n日本語","n_int":123,"n_pi":3.14,"b_true":true,"b_false":false,"v_null":null,"v_obj":{"k":1},"v_arr":[1,2]})";
        sparkles::JsonValue args_obj;
        CHECK(sparkles::JsonParser::parse(openai_args_json, args_obj) && args_obj.is_object(),
              "parse synthetic OpenAI tool arguments object");

        sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Call tool";
        sparkles::ChatMessage a1{}; a1.role = "assistant";
        sparkles::ChatToolCall tc{};
        tc.id   = "call_miss_0";
        tc.name = "typed_echo";
        /* Mirror sparkles_server.cpp preserve_json_strings=true for M5 on ToolReplayCache miss */
        for (const auto& k : args_obj.obj_keys) {
            const auto it = args_obj.obj.find(k);
            CHECK(it != args_obj.obj.end(), "missing obj key");
            tc.arguments.emplace_back(k, it->second.to_json(/*python_spacing=*/true));
        }
        a1.tool_calls = {tc};

        sparkles::ChatTemplateOptions no_think{};
        no_think.enable_thinking = 0;
        const auto rc = tok.apply_chat_template({u1, a1}, no_think);

        /* Extract decoded [ARGS] payload */
        std::string args_payload;
        for (size_t i = 0u; i < rc.token_ids.size(); ++i) {
            if (rc.token_ids[i] == tok.id_args) {
                std::vector<int32_t> span;
                for (size_t j = i + 1u; j < rc.token_ids.size(); ++j) {
                    if (rc.token_ids[j] == tok.id_tool_calls || rc.token_ids[j] == tok.id_eos) break;
                    span.push_back(rc.token_ids[j]);
                }
                args_payload = tok.decode(span, false);
                break;
            }
        }
        sparkles::JsonValue replayed;
        CHECK(sparkles::JsonParser::parse(args_payload, replayed) && replayed.is_object(),
              "replayed [ARGS] payload must parse as valid JSON object");

        auto check_str = [&](const char* key, const std::string& exp) -> bool {
            const auto* v = replayed.get(key);
            return v && v->is_string() && v->sval == exp;
        };
        CHECK(check_str("s_num", "123"),               "s_num must remain JSON string \"123\"");
        CHECK(check_str("s_true", "true"),             "s_true must remain JSON string \"true\"");
        CHECK(check_str("s_false", "false"),           "s_false must remain JSON string \"false\"");
        CHECK(check_str("s_null", "null"),             "s_null must remain JSON string \"null\"");
        CHECK(check_str("s_pi", "3.14"),               "s_pi must remain JSON string \"3.14\"");
        CHECK(check_str("s_obj", "{}"),                "s_obj must remain JSON string \"{}\"");
        CHECK(check_str("s_arr", "[]"),                "s_arr must remain JSON string \"[]\"");
        CHECK(check_str("s_quotes", "hello \"world\""),"s_quotes must preserve escaped quotes");
        CHECK(check_str("s_inner_q", "\"already\""),   "s_inner_q must preserve literal surrounding quotes");
        CHECK(check_str("s_utf8", "café\n日本語"),      "s_utf8 must preserve UTF-8 and newline");

        const auto* n_int = replayed.get("n_int");
        int64_t iv = 0;
        CHECK(n_int && n_int->is_number() && n_int->try_int64(iv) && iv == 123, "n_int must remain JSON int 123");
        const auto* n_pi = replayed.get("n_pi");
        double dv = 0.0;
        CHECK(n_pi && n_pi->is_number() && n_pi->try_double(dv) && std::fabs(dv - 3.14) < 1e-9,
              "n_pi must remain JSON float 3.14");
        const auto* b_true = replayed.get("b_true");
        CHECK(b_true && b_true->is_bool() && b_true->bval == true, "b_true must remain JSON true");
        const auto* b_false = replayed.get("b_false");
        CHECK(b_false && b_false->is_bool() && b_false->bval == false, "b_false must remain JSON false");
        const auto* v_null = replayed.get("v_null");
        CHECK(v_null && v_null->is_null(), "v_null must remain JSON null");
        const auto* v_obj = replayed.get("v_obj");
        int64_t kv = 0;
        CHECK(v_obj && v_obj->is_object() && v_obj->get("k") && v_obj->get("k")->try_int64(kv) && kv == 1,
              "v_obj must remain JSON object");
        const auto* v_arr = replayed.get("v_arr");
        CHECK(v_arr && v_arr->is_array() && v_arr->arr.size() == 2u, "v_arr must remain JSON array");
    }

    /* 3. M5 raw-string /v1/completions BOS prepending (encode_completion_bounded) */
    {
        const std::string raw = "Hello, world!";
        const auto raw_no_bos = tok.encode(raw, /*allow_special=*/false);
        const auto raw_allow_sp = tok.encode(raw, /*allow_special=*/true);
        CHECK(!raw_no_bos.empty() && raw_no_bos.front() != tok.id_bos,
              "low-level encode(raw, false) must NOT prepend BOS");
        CHECK(raw_allow_sp == raw_no_bos,
              "low-level encode(raw, true) without <s> must NOT prepend BOS");

        /* 3a. Normal raw string with add_bos=true -> [id_bos, ...raw_no_bos] */
        std::vector<int32_t> comp_bos;
        CHECK(tok.encode_completion_bounded(raw, /*add_bos=*/true, 0u, comp_bos),
              "encode_completion_bounded(raw, add_bos=true) failed");
        CHECK(comp_bos.size() == raw_no_bos.size() + 1u && comp_bos.front() == tok.id_bos,
              "normal raw completion prompt must prepend single BOS <s>");
        CHECK(std::equal(raw_no_bos.begin(), raw_no_bos.end(), comp_bos.begin() + 1),
              "completion payload tokens after BOS must match encode(raw, false)");

        /* 3b. Prompt already starting with "<s>" -> single BOS (no double-BOS!) */
        std::vector<int32_t> comp_prefixed;
        CHECK(tok.encode_completion_bounded("<s>" + raw, /*add_bos=*/true, 0u, comp_prefixed),
              "encode_completion_bounded(\"<s>\" + raw, add_bos=true) failed");
        CHECK(comp_prefixed == comp_bos,
              "prompt already starting with <s> must emit single BOS without double-BOS");

        /* 3c. Bare "<s>" -> single [id_bos] */
        std::vector<int32_t> comp_only_bos;
        CHECK(tok.encode_completion_bounded("<s>", /*add_bos=*/true, 0u, comp_only_bos),
              "encode_completion_bounded(\"<s>\", add_bos=true) failed");
        CHECK(comp_only_bos.size() == 1u && comp_only_bos[0] == tok.id_bos,
              "bare \"<s>\" prompt must emit single BOS token");

        /* 3d. Double "<s><s>Hello" -> single leading BOS, second "<s>" encoded as literal text */
        std::vector<int32_t> comp_double_str;
        CHECK(tok.encode_completion_bounded("<s><s>Hello", /*add_bos=*/true, 0u, comp_double_str),
              "encode_completion_bounded(\"<s><s>Hello\", add_bos=true) failed");
        CHECK(comp_double_str.size() >= 2u && comp_double_str[0] == tok.id_bos &&
              comp_double_str[1] != tok.id_bos,
              "leading <s> must be consumed at most once (no double-BOS)");

        /* 3e. Empty string -> empty token vector (preserves HTTP 400 empty-prompt semantics) */
        std::vector<int32_t> comp_empty_bos;
        CHECK(tok.encode_completion_bounded("", /*add_bos=*/true, 0u, comp_empty_bos) && comp_empty_bos.empty(),
              "empty string with add_bos=true must produce empty tokens");
        std::vector<int32_t> comp_empty_no_bos;
        CHECK(tok.encode_completion_bounded("", /*add_bos=*/false, 0u, comp_empty_no_bos) && comp_empty_no_bos.empty(),
              "empty string with add_bos=false must produce empty tokens");

        /* 3f. add_bos=false -> identical to encode(..., false) (no BOS prepended) */
        std::vector<int32_t> comp_no_bos;
        CHECK(tok.encode_completion_bounded(raw, /*add_bos=*/false, 0u, comp_no_bos) &&
              comp_no_bos == raw_no_bos,
              "add_bos=false must match encode(raw, false) without BOS");
        std::vector<int32_t> comp_no_bos_s;
        CHECK(tok.encode_completion_bounded("<s>" + raw, /*add_bos=*/false, 0u, comp_no_bos_s) &&
              comp_no_bos_s == tok.encode("<s>" + raw, false),
              "add_bos=false on \"<s>...\" must encode literally without special BOS");

        /* 3g. max_tokens enforcement inclusive of prepended BOS */
        std::vector<int32_t> cap_exact;
        CHECK(tok.encode_completion_bounded(raw, /*add_bos=*/true, comp_bos.size(), cap_exact) &&
              cap_exact == comp_bos,
              "encode_completion_bounded must succeed at exact max_tokens cap inclusive of BOS");
        std::vector<int32_t> cap_short;
        CHECK(!tok.encode_completion_bounded(raw, /*add_bos=*/true, comp_bos.size() - 1u, cap_short),
              "encode_completion_bounded must fail when BOS + payload exceeds max_tokens");
    }

    std::printf("[PASS] M5 raw-string completion BOS prepending & tool-arg primitive-string guard\n");
    return 0;
}

int test_m5_parallel_memoized_bpe_parity_and_speed(const std::string& tmp_dir) {
    /* 1. Build a rich synthetic Tekken tokenizer with multi-byte ASCII/UTF-8 merges + special tokens. */
    const std::string tok_dir = tmp_dir + "/tekken_par_bpe";
    ::mkdir(tok_dir.c_str(), 0755);

    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1400,"version":"v15"},"special_tokens":[)";
    json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
    json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
    json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
    json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
    json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
    json += R"({"rank":34,"token_str":"[THINK]","is_control":false},)";
    json += R"({"rank":35,"token_str":"[/THINK]","is_control":false})";
    json += R"(],"vocab":[)";
    for (int b = 0; b < 256; ++b) {
        if (b > 0) json += ",";
        std::string s(1u, (char)b);
        json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
    }
    const std::vector<std::string> merges = {
        "th", "he", "the", " the", "in", "ng", "ing", "er", "re", "on", "at", "en",
        "es", "or", "te", "ti", "al", "an", "de", "co", "ro", "st", "li", "ri",
        " function", " return", " const", " uint32", " value", " cache", " token",
        "123", "456", "789", "000", "    ", "\r\n", "\n\n", "///", "café", "日本", "語", "🚀"
    };
    for (size_t i = 0u; i < merges.size(); ++i) {
        json += ",{\"rank\":" + std::to_string(256u + i) + ",\"token_bytes\":\"" + b64_enc(merges[i]) + "\"}";
    }
    json += "]}";
    CHECK(write_text(tok_dir + "/tekken.json", json), "write synthetic par BPE tekken.json");

    sparkles::M5Tokenizer syn_tok;
    CHECK(syn_tok.load(tok_dir), "load synthetic par BPE tokenizer");

    /* Construct an adversarial corpus covering every regex boundary & UTF-8 edge case:
     * CRLF, \n/, \n//, trailing spaces, right-grouped digits, contractions, emojis, CJK,
     * accented Latin, invalid UTF-8 bytes, and special tokens. */
    const std::string block =
        "The quick brown fox jumps over 1234567890 lazy dogs! don't can't we're I've they'll\n"
        "/leading/slash/after/newline\r\n"
        "//double/slash\n"
        "   indented    spaces   \n\n"
        "café naïve résumé — 日本語テスト漢字カタカナひらがな 🚀🔥⚡👨‍👩‍👧‍👦\n"
        "const uint32_t value = compute_cache_token(idx + 42, \"[INST]literal[/INST]\");\n"
        "0 12 123 1234 12345 123456 1234567 123456789 98765432101234567890\n"
        "...\n---\n///\n\t\t\r\n"
        "InvalidUTF8:\x80\xFE\xFF\xC0\xAF end.\n";

    std::string multi_line;
    multi_line.reserve(block.size() * 120u);
    for (int i = 0; i < 120; ++i) {
        if (i % 25 == 0) multi_line += "<s>[INST]";
        multi_line += block;
        if (i % 25 == 0) multi_line += "[/INST][THINK]ok[/THINK]</s>\n";
    }

    /* Single-line corpus (ZERO newlines -> forces Path B: serial pretokenize + parallel BPE). */
    std::string single_line;
    single_line.reserve(64u * 1024u);
    for (int i = 0; i < 400; ++i) {
        single_line += "{\"id\":" + std::to_string(i * 12345 + 67) +
                       ",\"text\":\"the quick café 日本語 🚀 function return const value\"}, ";
    }

    auto verify_exact = [&](const sparkles::M5Tokenizer& t, std::string_view s, bool allow_sp, const char* label) -> bool {
        const auto ref = t.encode_single_thread(s, allow_sp);
        const auto par1 = t.encode(s, allow_sp);
        const auto par2 = t.encode(s, allow_sp); /* warm memoization cache */
        if (ref != par1 || ref != par2) {
            std::fprintf(stderr, "[FAIL] %s mismatch: ref=%zu par1=%zu par2=%zu\n",
                         label, ref.size(), par1.size(), par2.size());
            return false;
        }
        /* Also verify encode_bounded exact cap & overflow truncation */
        if (ref.size() > 1200u) {
            std::vector<int32_t> capped;
            if (!t.encode_bounded(s, allow_sp, ref.size(), capped) || capped != ref) {
                std::fprintf(stderr, "[FAIL] %s exact max_tokens cap failed\n", label);
                return false;
            }
            std::vector<int32_t> trunc;
            if (t.encode_bounded(s, allow_sp, 1111u, trunc) || trunc.size() != 1111u ||
                !std::equal(trunc.begin(), trunc.end(), ref.begin())) {
                std::fprintf(stderr, "[FAIL] %s truncated max_tokens=1111 failed\n", label);
                return false;
            }
        }
        return true;
    };

    CHECK(verify_exact(syn_tok, multi_line, false, "synthetic multi_line allow_special=false"),
          "synthetic multi_line allow_special=false parity failed");
    CHECK(verify_exact(syn_tok, multi_line, true, "synthetic multi_line allow_special=true"),
          "synthetic multi_line allow_special=true parity failed");
    CHECK(verify_exact(syn_tok, single_line, false, "synthetic single_line allow_special=false"),
          "synthetic single_line allow_special=false parity failed");
    CHECK(verify_exact(syn_tok, single_line, true, "synthetic single_line allow_special=true"),
          "synthetic single_line allow_special=true parity failed");

    /* Cache-isolation check: second tokenizer with shifted rank order must NEVER reuse first's cache! */
    {
        const std::string tok2_dir = tmp_dir + "/tekken_par_bpe2";
        ::mkdir(tok2_dir.c_str(), 0755);
        std::string j2 = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1400,"version":"v15"},"special_tokens":[{"rank":0,"token_str":"<unk>","is_control":true}],"vocab":[)";
        for (int b = 0; b < 256; ++b) {
            if (b > 0) j2 += ",";
            std::string s(1u, (char)b);
            j2 += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
        }
        /* Reversed merge ranks */
        for (size_t i = 0u; i < merges.size(); ++i) {
            j2 += ",{\"rank\":" + std::to_string(256u + i) + ",\"token_bytes\":\"" +
                  b64_enc(merges[merges.size() - 1u - i]) + "\"}";
        }
        j2 += "]}";
        CHECK(write_text(tok2_dir + "/tekken.json", j2), "write tok2 tekken.json");
        sparkles::M5Tokenizer tok2;
        CHECK(tok2.load(tok2_dir), "load tok2");
        CHECK(verify_exact(tok2, multi_line, false, "tok2 cache isolation"),
              "thread-local cache isolation across tokenizer instances failed");
    }

    /* Concurrent multi-thread stress test (4 caller threads simultaneously encoding 32K+ prompts) */
    {
        const auto ref_ml = syn_tok.encode_single_thread(multi_line, false);
        const auto ref_sl = syn_tok.encode_single_thread(single_line, false);
        std::vector<int> errs(4, 0);
        std::vector<std::thread> threads;
        for (int ti = 0; ti < 4; ++ti) {
            threads.emplace_back([&, ti]() {
                for (int r = 0; r < 4; ++r) {
                    const auto got_ml = syn_tok.encode(multi_line, false);
                    const auto got_sl = syn_tok.encode(single_line, false);
                    if (got_ml != ref_ml || got_sl != ref_sl) {
                        errs[ti] = 1;
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (int e : errs) CHECK(e == 0, "concurrent multi-thread BPE encode parity failed");
    }

    /* 2. Real Mistral-5-Nano 262,144-vocab Tekken benchmark + 128K-token bit-exact parity (if present) */
    const char* env_model_dir = std::getenv("M5_MODEL_DIR");
    const std::string real_model_dir =
        (env_model_dir && *env_model_dir) ? std::string(env_model_dir) : std::string("models/Mistral-5-Nano");
    struct stat st{};
    if (::stat((real_model_dir + "/tekken.json").c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
        sparkles::M5Tokenizer real_tok;
        CHECK(real_tok.load(real_model_dir), "load real Mistral-5-Nano tekken.json");

        /* Build realistic ~32K-token and ~128K-token prompts (code + prose + JSON + Unicode) */
        const std::string unit =
            "Section 4.2: Distributed KV-cache radix prefix routing for NemotronShortcut-Nano.\n"
            "When evaluating long-context reasoning trajectories (32,768 to 262,144 tokens), each "
            "request executes 32 Gated DeltaProduct layers interleaved with 12 NoPE MQA + DSA "
            "sparse attention layers and 28 Shortcut Latent MoE blocks (512 experts, top-10).\n"
            "  const uint32_t page_id = page_table[pos / 16u]; // 16-token paged KV layout\n"
            "  float score = dot_fp8(q_idx, k_idx, 128) * scale_k; // café 日本語 🚀 1234567890\n\n";

        auto build_target_tokens = [&](size_t target_toks) -> std::string {
            const size_t unit_toks = std::max<size_t>(1u, real_tok.encode_single_thread(unit, false).size());
            const size_t reps = (target_toks + unit_toks - 1u) / unit_toks;
            std::string s;
            s.reserve(reps * unit.size() + reps * 24u);
            for (size_t i = 0u; i < reps; ++i) {
                s += "[Item " + std::to_string(i) + "] ";
                s += unit;
            }
            return s;
        };

        const std::string p32k  = build_target_tokens(32768u);
        const std::string p128k = build_target_tokens(131072u);

        CHECK(verify_exact(real_tok, multi_line, true, "real tekken adversarial allow_special=true"),
              "real tekken adversarial parity failed");
        CHECK(verify_exact(real_tok, single_line, false, "real tekken single_line allow_special=false"),
              "real tekken single_line parity failed");

        auto bench_ms = [&](const std::string& s, bool parallel, std::vector<int32_t>& out_ids) -> double {
            const auto t0 = std::chrono::steady_clock::now();
            out_ids = parallel ? real_tok.encode(s, false) : real_tok.encode_single_thread(s, false);
            const auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        /* Warm thread pool & memoization cache once, then measure median of 3 runs */
        std::vector<int32_t> ref32, par32, ref128, par128;
        const double ser32_ms  = bench_ms(p32k, false, ref32);
        (void)bench_ms(p32k, true, par32); /* warmup */
        double par32_ms = 1e9;
        for (int r = 0; r < 3; ++r) par32_ms = std::min(par32_ms, bench_ms(p32k, true, par32));
        CHECK(ref32 == par32 && ref32.size() >= 32000u, "real tekken 32K bit-exact parity failed");

        const double ser128_ms = bench_ms(p128k, false, ref128);
        double par128_ms = 1e9;
        for (int r = 0; r < 3; ++r) par128_ms = std::min(par128_ms, bench_ms(p128k, true, par128));
        CHECK(ref128 == par128 && ref128.size() >= 128000u, "real tekken 128K bit-exact parity failed");

        std::printf("[BENCH] M5Tokenizer Tekken 262K BPE: 32K (%zu toks) serial=%.2f ms -> parallel+memo=%.2f ms (%.2fx); "
                    "128K (%zu toks) serial=%.2f ms -> parallel+memo=%.2f ms (%.2fx)\n",
                    ref32.size(), ser32_ms, par32_ms, ser32_ms / std::max(par32_ms, 1e-6),
                    ref128.size(), ser128_ms, par128_ms, ser128_ms / std::max(par128_ms, 1e-6));
    }

    std::printf("[PASS] Parallel + memoized M5Tokenizer BPE 100%% bit-exact parity & long-prompt throughput\n");
    return 0;
}

int test_m5_json_depth_tool_call_guard(const std::string& tmp_dir) {
    auto b64_enc = [](const std::string& in) -> std::string {
        static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        size_t i = 0u;
        while (i < in.size()) {
            uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
            const bool has1 = (i < in.size());
            if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
            const bool has2 = (i < in.size());
            if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
            out.push_back(has2 ? kTab[v & 63u] : '=');
        }
        return out;
    };

    /* Test BOTH is_control=true and is_control=false on [THINK]/[/THINK] (matching Tekken v15!). */
    for (int think_ctrl = 0; think_ctrl <= 1; ++think_ctrl) {
        const std::string tok_dir = tmp_dir + "/tekken_json_depth_" + std::to_string(think_ctrl);
        ::mkdir(tok_dir.c_str(), 0755);

        const std::string tc_bool = think_ctrl ? "true" : "false";
        std::string json = R"({"config":{"default_num_special_tokens":1000,"default_vocab_size":1300,"version":"v15"},"special_tokens":[)";
        json += R"({"rank":0,"token_str":"<unk>","is_control":true},)";
        json += R"({"rank":1,"token_str":"<s>","is_control":true},)";
        json += R"({"rank":2,"token_str":"</s>","is_control":true},)";
        json += R"({"rank":3,"token_str":"[INST]","is_control":true},)";
        json += R"({"rank":4,"token_str":"[/INST]","is_control":true},)";
        json += R"({"rank":9,"token_str":"[TOOL_CALLS]","is_control":true},)";
        json += R"({"rank":32,"token_str":"[ARGS]","is_control":true},)";
        json += R"({"rank":33,"token_str":"[CALL_ID]","is_control":true},)";
        json += R"({"rank":34,"token_str":"[THINK]","is_control":)" + tc_bool + "},";
        json += R"({"rank":35,"token_str":"[/THINK]","is_control":)" + tc_bool + "}";
        json += R"(],"vocab":[)";
        for (int b = 0; b < 256; ++b) {
            if (b > 0) json += ",";
            std::string s(1u, (char)b);
            json += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + b64_enc(s) + "\"}";
        }
        json += "]}";
        CHECK(write_text(tok_dir + "/tekken.json", json), "write json_depth tekken.json");

        sparkles::M5Tokenizer tok;
        CHECK(tok.load(tok_dir), "load json_depth tekken.json");

        auto append_text = [&](std::vector<int32_t>& seq, std::string_view text) {
            auto ids = tok.encode(text, false);
            seq.insert(seq.end(), ids.begin(), ids.end());
        };

        struct DecOut {
            std::string reasoning;
            std::string content;
            std::vector<sparkles::CompletedToolCall> calls;
            bool has_error = false;
        };
        auto run_dec = [&](const std::vector<int32_t>& toks) -> DecOut {
            sparkles::StreamDecoderOptions o{};
            o.start_in_think       = false;
            o.split_think          = true;
            o.parse_tool_calls     = true;
            o.skip_special_in_text = true;
            o.call_id_seed         = 42ull;
            auto dec = tok.create_stream_decoder(o);
            DecOut r{};
            for (int32_t tid : toks) {
                auto d = dec->push_token(tid);
                r.reasoning += d.reasoning;
                r.content   += d.content;
            }
            auto fin = dec->finish();
            r.reasoning += fin.reasoning;
            r.content   += fin.content;
            r.calls     = dec->completed_tool_calls();
            r.has_error = dec->has_tool_error();
            return r;
        };

        /* 1. Single tool call whose JSON string argument contains literal [THINK], [/THINK],
         * [TOOL_CALLS], [ARGS], escaped quotes, and nested object braces. */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "write_file");
            seq.push_back(tok.id_args);
            append_text(seq, R"({"path":"t.cpp","nested":{"code":"a \"q\" )");
            seq.push_back(tok.id_begin_think);
            append_text(seq, "inner");
            seq.push_back(tok.id_end_think);
            append_text(seq, " and ");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "fake");
            seq.push_back(tok.id_args);
            append_text(seq, R"J({}"}})J");

            const DecOut r = run_dec(seq);
            CHECK(!r.has_error && r.content.empty() && r.reasoning.empty(),
                  "literal [THINK]/[TOOL_CALLS] inside JSON string must not leak or error");
            CHECK(r.calls.size() == 1u && r.calls[0].name == "write_file",
                  "literal [THINK]/[TOOL_CALLS] inside JSON string must produce single tool call");

            sparkles::JsonValue parsed;
            CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, parsed) && parsed.is_object(),
                  "parsed tool arguments must be valid JSON object");
            const sparkles::JsonValue* nested = parsed.get("nested");
            CHECK(nested && nested->is_object() &&
                  nested->str_or("code") == "a \"q\" [THINK]inner[/THINK] and [TOOL_CALLS]fake[ARGS]{}",
                  "exact literal control tokens must be preserved inside JSON string payload");

            /* Prefix-cache visible-key parity for Turn 1 -> Turn 2 replay */
            sparkles::ChatMessage u1{}; u1.role = "user"; u1.content = "Write t.cpp";
            sparkles::ChatTemplateOptions no_think{}; no_think.enable_thinking = 0;
            const auto rc_t1 = tok.apply_chat_template({u1}, no_think);
            std::vector<int32_t> gen_eos = seq;
            gen_eos.push_back(tok.id_eos);
            const std::string vis_t1 = tok.build_completed_turn_visible_key(
                rc_t1.visible_prefix_before_gen, gen_eos, false);

            sparkles::ChatMessage a1{}; a1.role = "assistant";
            sparkles::ChatToolCall tc_rep{};
            tc_rep.id               = r.calls[0].id;
            tc_rep.name             = r.calls[0].name;
            tc_rep.raw_xml_override = r.calls[0].raw_xml_body;
            a1.tool_calls           = {tc_rep};
            const auto rc_t2 = tok.apply_chat_template({u1, a1}, no_think);
            CHECK(rc_t2.visible_bytes == vis_t1,
                  "M5 visible_bytes must match Turn-1 visible key when [THINK]/[TOOL_CALLS] appear inside JSON string");
        }

        /* 2. Back-to-back [TOOL_CALLS] after closed JSON object (including escaped trailing '\\')
         * plus post-call real [THINK]...[/THINK] block still work cleanly. */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "write_file");
            seq.push_back(tok.id_args);
            append_text(seq, R"({"s":"ok )");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, R"( tail\\"})");
            /* Object is now closed -> real second [TOOL_CALLS]! */
            seq.push_back(tok.id_tool_calls);
            append_text(seq, "ping");
            seq.push_back(tok.id_args);
            append_text(seq, "{}");
            /* Object is now closed -> real [THINK]...[/THINK] block! */
            seq.push_back(tok.id_begin_think);
            append_text(seq, "done thinking");
            seq.push_back(tok.id_end_think);

            const DecOut r = run_dec(seq);
            CHECK(!r.has_error && r.content.empty() && r.calls.size() == 2u,
                  "back-to-back [TOOL_CALLS] after closed JSON object must emit 2 calls");
            CHECK(r.calls[0].name == "write_file" && r.calls[1].name == "ping" &&
                  r.calls[1].arguments_json == "{}",
                  "back-to-back tool call names/args mismatch");
            sparkles::JsonValue j0;
            CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, j0) &&
                  j0.str_or("s") == "ok [TOOL_CALLS] tail\\",
                  "escaped backslash before closing quote must properly close JSON string");
            CHECK(r.reasoning == "done thinking",
                  "real [THINK] after closed JSON object must route to reasoning");
        }

        /* 3. Legacy JSON array format with literal [THINK] / [TOOL_CALLS] inside string */
        {
            std::vector<int32_t> seq;
            seq.push_back(tok.id_tool_calls);
            append_text(seq, R"([{"name":"echo","arguments":{"text":"arr )");
            seq.push_back(tok.id_begin_think);
            append_text(seq, " ");
            seq.push_back(tok.id_tool_calls);
            append_text(seq, R"("}}])");

            const DecOut r = run_dec(seq);
            CHECK(!r.has_error && r.content.empty() && r.calls.size() == 1u &&
                  r.calls[0].name == "echo" &&
                  r.calls[0].arguments_json == R"({"text":"arr [THINK] [TOOL_CALLS]"})",
                  "legacy JSON array format must preserve literal [THINK]/[TOOL_CALLS] inside string");
        }
    }

    std::printf("[PASS] M5 JSON-depth tool-call guard (literal [THINK]/[TOOL_CALLS] inside strings, escapes, back-to-back, visible key)\n");
    return 0;
}

int test_m5_suffix_cycle_advancing_counter() {
    ::setenv("SPARKLES_M5_SUFFIX_CYCLE", "1", 1);
    /* Build a synthetic Tekken-like numeric vocabulary with min_normal_tok = 1000:
     *   1000..1999 -> "0".."999" (plain)
     *   2000..2099 -> "00".."99" (zpad2)
     *   3000..3999 -> "000".."999" (zpad3)
     *   4000..4099 -> " 0".." 99" (space-prefixed digits)
     *   5000+      -> template punctuation / identifiers */
    M5VocabNumTable tbl;
    for (int v = 0; v < 1000; ++v) {
        const std::string s = std::to_string(v);
        tbl.register_token(1000 + v, s.c_str(), s.size());
    }
    for (int v = 0; v < 100; ++v) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "%02d", v);
        tbl.register_token(2000 + v, buf, 2u);
    }
    for (int v = 0; v < 1000; ++v) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "%03d", v);
        tbl.register_token(3000 + v, buf, 3u);
    }
    for (int v = 0; v < 100; ++v) {
        const std::string s = " " + std::to_string(v);
        tbl.register_token(4000 + v, s.c_str(), s.size());
    }
    tbl.finalize();
    CHECK(tbl.ready, "M5VocabNumTable must be ready after finalize()");

    constexpr int32_t kMinNorm = 1000;
    auto T_NUM   = [](int v) -> int32_t { return 1000 + v; };
    auto T_ZP3   = [](int v) -> int32_t { return 3000 + v; };
    auto T_SPNUM = [](int v) -> int32_t { return 4000 + v; };
    constexpr int32_t T_LBRACE = 5001, T_ID = 5002, T_COLON = 5003, T_COMMA = 5004;
    constexpr int32_t T_OK = 5005, T_RBRACE = 5006, T_NL = 5007;
    constexpr int32_t T_ROW = 5010, T_UNDER = 5011, T_EQ = 5012, T_VAL = 5013;

    /* 1. Case A: JSON cycle with +1 advancing counter projected across multiple cycles up to 64 tokens */
    {
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 1; id <= 3; ++id) {
            h.insert(h.end(), {T_LBRACE, T_ID, T_COLON, T_NUM(id), T_COMMA, T_OK, T_RBRACE, T_NL});
        }
        h.insert(h.end(), {T_LBRACE, T_ID, T_COLON});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());

        const auto m = cs.lookup_with_extra(nullptr, 0, 64, true, kMinNorm, &tbl);
        CHECK(m.count == 64, "JSON +1 cycle must project full 64 tokens across multiple cycles");
        for (int cyc = 0; cyc < 8; ++cyc) {
            const int base = cyc * 8;
            CHECK(m.tokens[base + 0] == T_NUM(4 + cyc), "JSON cycle counter value mismatch");
            CHECK(m.tokens[base + 1] == T_COMMA && m.tokens[base + 2] == T_OK &&
                  m.tokens[base + 3] == T_RBRACE && m.tokens[base + 4] == T_NL &&
                  m.tokens[base + 5] == T_LBRACE && m.tokens[base + 6] == T_ID &&
                  m.tokens[base + 7] == T_COLON,
                  "JSON cycle template tokens mismatch");
        }
    }

    /* 2. Multi-digit & 1-token -> 2-token Tekken right-grouped transition (998 -> 999 -> 1000 -> 1001) */
    {
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 997; id <= 999; ++id) {
            h.insert(h.end(), {T_ROW, T_UNDER, T_NUM(id), T_EQ, T_VAL, T_NL});
        }
        h.insert(h.end(), {T_ROW, T_UNDER});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());

        const auto m = cs.lookup_with_extra(nullptr, 0, 32, true, kMinNorm, &tbl);
        /* Expected: "1", "000", "=", "val", "\n", "row", "_", "1", "001", "=", "val", "\n", ... */
        CHECK(m.count >= 21, "999->1000->1001 transition must project >= 3 cycles");
        CHECK(m.tokens[0] == T_NUM(1) && m.tokens[1] == T_ZP3(0) &&
              m.tokens[2] == T_EQ && m.tokens[3] == T_VAL && m.tokens[4] == T_NL &&
              m.tokens[5] == T_ROW && m.tokens[6] == T_UNDER &&
              m.tokens[7] == T_NUM(1) && m.tokens[8] == T_ZP3(1) &&
              m.tokens[9] == T_EQ && m.tokens[10] == T_VAL && m.tokens[11] == T_NL &&
              m.tokens[12] == T_ROW && m.tokens[13] == T_UNDER &&
              m.tokens[14] == T_NUM(1) && m.tokens[15] == T_ZP3(2),
              "999->1000->1001->1002 multi-token right-grouped counter mismatch");
    }

    /* 3. Zero-padded 3-digit counter (001 -> 002 -> 003 -> 004 -> 005) */
    {
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 1; id <= 3; ++id) {
            h.insert(h.end(), {T_ROW, T_UNDER, T_ZP3(id), T_COMMA, T_NL});
        }
        h.insert(h.end(), {T_ROW, T_UNDER});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());

        const auto m = cs.lookup_with_extra(nullptr, 0, 15, true, kMinNorm, &tbl);
        CHECK(m.count == 15 && m.tokens[0] == T_ZP3(4) && m.tokens[5] == T_ZP3(5) && m.tokens[10] == T_ZP3(6),
              "zero-padded 001->002->003->004 counter mismatch");
    }

    /* 4. Step +10 and countdown -1 (safely stops before negative -1!) */
    {
        M5ConsensusSuffix cs10;
        std::vector<int32_t> h10;
        for (int v : {10, 20, 30}) {
            h10.insert(h10.end(), {T_ID, T_COLON, T_NUM(v), T_COMMA, T_NL});
        }
        h10.insert(h10.end(), {T_ID, T_COLON});
        cs10.observe_span(0u, h10.data(), (uint32_t)h10.size());
        const auto m10 = cs10.lookup_with_extra(nullptr, 0, 15, true, kMinNorm, &tbl);
        CHECK(m10.count == 15 && m10.tokens[0] == T_NUM(40) && m10.tokens[5] == T_NUM(50) && m10.tokens[10] == T_NUM(60),
              "+10 advancing counter mismatch");

        M5ConsensusSuffix cs_dn;
        std::vector<int32_t> h_dn;
        for (int v : {4, 3, 2}) {
            h_dn.insert(h_dn.end(), {T_ID, T_COLON, T_NUM(v), T_COMMA, T_NL});
        }
        h_dn.insert(h_dn.end(), {T_ID, T_COLON});
        cs_dn.observe_span(0u, h_dn.data(), (uint32_t)h_dn.size());
        const auto m_dn = cs_dn.lookup_with_extra(nullptr, 0, 20, true, kMinNorm, &tbl);
        /* Emits: 1, ",", "\n", "id", ":", 0, ",", "\n", "id", ":" (10 tokens), then STOPS before -1! */
        CHECK(m_dn.count == 10 && m_dn.tokens[0] == T_NUM(1) && m_dn.tokens[5] == T_NUM(0),
              "-1 countdown must emit 1, 0 and stop cleanly before negative -1");
    }

    /* 5. Case B: Query tail ON or AFTER a novel advancing counter (row_3 and row_3 =) */
    {
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 0; id <= 2; ++id) {
            h.insert(h.end(), {T_ROW, T_UNDER, T_NUM(id), T_EQ, T_VAL, T_NL});
        }
        h.insert(h.end(), {T_ROW, T_UNDER, T_NUM(3)});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());

        const auto m_on = cs.lookup_with_extra(nullptr, 0, 18, true, kMinNorm, &tbl);
        CHECK(m_on.count == 18 &&
              m_on.tokens[0] == T_EQ && m_on.tokens[1] == T_VAL && m_on.tokens[2] == T_NL &&
              m_on.tokens[3] == T_ROW && m_on.tokens[4] == T_UNDER && m_on.tokens[5] == T_NUM(4) &&
              m_on.tokens[11] == T_NUM(5),
              "Case B on-counter (row_3) prediction mismatch");

        const int32_t extra_eq[1] = {T_EQ};
        const auto m_after = cs.lookup_with_extra(extra_eq, 1, 14, true, kMinNorm, &tbl);
        CHECK(m_after.count == 14 &&
              m_after.tokens[0] == T_VAL && m_after.tokens[1] == T_NL &&
              m_after.tokens[2] == T_ROW && m_after.tokens[3] == T_UNDER && m_after.tokens[4] == T_NUM(4),
              "Case B post-counter (row_3 =) prediction mismatch");
    }

    /* 6. Digit-prefixed tokens (" 1", " 2", " 3" -> " 4") */
    {
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 1; id <= 3; ++id) {
            h.insert(h.end(), {T_LBRACE, T_ID, T_COLON, T_SPNUM(id), T_RBRACE, T_NL});
        }
        h.insert(h.end(), {T_LBRACE, T_ID, T_COLON});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());
        const auto m = cs.lookup_with_extra(nullptr, 0, 12, true, kMinNorm, &tbl);
        CHECK(m.count == 12 && m.tokens[0] == T_SPNUM(4) && m.tokens[6] == T_SPNUM(5),
              "digit-prefixed token advancing counter mismatch");
    }

    /* 7. Safety: non-matching irregular numbers must NOT trigger; control token (<1000) barrier must stop */
    {
        M5ConsensusSuffix cs_irr;
        std::vector<int32_t> h_irr;
        for (int v : {1, 7, 2}) {
            h_irr.insert(h_irr.end(), {T_ID, T_COLON, T_NUM(v), T_COMMA, T_NL});
        }
        h_irr.insert(h_irr.end(), {T_ID, T_COLON});
        cs_irr.observe_span(0u, h_irr.data(), (uint32_t)h_irr.size());
        const auto m_irr = cs_irr.lookup_with_extra(nullptr, 0, 16, true, kMinNorm, &tbl);
        CHECK(m_irr.count == 0, "irregular non-arithmetic numbers (1, 7, 2) must NOT trigger counter prediction");

        M5ConsensusSuffix cs_ctrl;
        constexpr int32_t T_CTRL_EOS = 2; /* < 1000 control token! */
        std::vector<int32_t> h_ctrl;
        for (int id = 1; id <= 3; ++id) {
            h_ctrl.insert(h_ctrl.end(), {T_LBRACE, T_ID, T_COLON, T_NUM(id), T_COMMA, T_OK, T_CTRL_EOS});
        }
        h_ctrl.insert(h_ctrl.end(), {T_LBRACE, T_ID, T_COLON});
        cs_ctrl.observe_span(0u, h_ctrl.data(), (uint32_t)h_ctrl.size());
        const auto m_ctrl = cs_ctrl.lookup_with_extra(nullptr, 0, 16, true, kMinNorm, &tbl);
        /* Must emit ONLY "4", ",", "ok" and stop strictly before T_CTRL_EOS (2 < 1000)! */
        CHECK(m_ctrl.count == 3 && m_ctrl.tokens[0] == T_NUM(4) &&
              m_ctrl.tokens[1] == T_COMMA && m_ctrl.tokens[2] == T_OK,
              "control-token barrier (< 1000) must halt cycle projection before special tokens");
    }

    /* 8. Default unset / SPARKLES_M5_SUFFIX_CYCLE=0 disables advancing-counter prediction cleanly */
    {
        ::unsetenv("SPARKLES_M5_SUFFIX_CYCLE");
        M5ConsensusSuffix cs;
        std::vector<int32_t> h;
        for (int id = 1; id <= 3; ++id) {
            h.insert(h.end(), {T_LBRACE, T_ID, T_COLON, T_NUM(id), T_COMMA, T_OK, T_RBRACE, T_NL});
        }
        h.insert(h.end(), {T_LBRACE, T_ID, T_COLON});
        cs.observe_span(0u, h.data(), (uint32_t)h.size());
        const auto m_off = cs.lookup_with_extra(nullptr, 0, 16, true, kMinNorm, &tbl);
        CHECK(m_off.count == 0, "default unset SPARKLES_M5_SUFFIX_CYCLE must disable advancing-counter proposals");
        ::setenv("SPARKLES_M5_SUFFIX_CYCLE", "1", 1);
    }

    /* 9. Latency & real Tekken tekken.json smoke (when real model present) */
    {
        const char* m5_dir_env = std::getenv("M5_MODEL_DIR");
        const std::string real_tekken =
            (m5_dir_env && m5_dir_env[0] != '\0')
                ? (std::string(m5_dir_env) + "/tekken.json")
                : std::string("models/Mistral-5-Nano/tekken.json");
        if (std::filesystem::exists(real_tekken)) {
            M5VocabNumTable real_tbl;
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(real_tbl.load_from_tekken_json(real_tekken), "load_from_tekken_json failed on real Mistral-5-Nano");
            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            int32_t enc[2]{};
            CHECK(real_tbl.encode_number(42, 0u, false, 2u, true, 1000, enc) == 1 && enc[0] >= 1000,
                  "real Tekken encode(42) failed");
            CHECK(real_tbl.encode_number(1000, 0u, false, 4u, true, 1000, enc) == 2 &&
                  enc[0] == real_tbl.plain_tok[1] && enc[1] == real_tbl.zpad3_tok[0],
                  "real Tekken right-grouped encode(1000) failed");

            /* Measure hot-path lookup latency (< 5 us required!) */
            M5ConsensusSuffix cs;
            std::vector<int32_t> h;
            for (int id = 1; id <= 3; ++id) {
                h.insert(h.end(), {T_LBRACE, T_ID, T_COLON, real_tbl.plain_tok[id], T_COMMA, T_OK, T_RBRACE, T_NL});
            }
            h.insert(h.end(), {T_LBRACE, T_ID, T_COLON});
            cs.observe_span(0u, h.data(), (uint32_t)h.size());
            const auto l0 = std::chrono::steady_clock::now();
            volatile int acc = 0;
            for (int it = 0; it < 1000; ++it) {
                acc += cs.lookup_with_extra(nullptr, 0, 64, true, 1000, &real_tbl).count;
            }
            const double us_per_call = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - l0).count() / 1000.0;
            CHECK(acc == 64000 && us_per_call < 5.0, "Cycle/Counter lookup must stay < 5 us/call");
            std::printf("[BENCH] M5VocabNumTable tekken.json load=%.1f ms | Cycle/Counter 64-tok lookup=%.2f us/call\n",
                        load_ms, us_per_call);
        }
    }

    ::unsetenv("SPARKLES_M5_SUFFIX_CYCLE");
    std::printf("[PASS] M5ConsensusSuffix Cycle & Advancing-Counter predictor (+1/+10/-1, 999->1000, zpad, Case A/B, control barrier, <5us)\n");
    return 0;
}

} /* anonymous namespace */

int main() {
    char tmpl[] = "/tmp/sparkles_m5_test_XXXXXX";
    char* tmp_c = ::mkdtemp(tmpl);
    CHECK(tmp_c != nullptr, "mkdtemp failed");
    const std::string tmp_dir(tmp_c);

    int rc = 0;
    if (rc == 0 && test_nano_flash_patterns_and_config(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_sharded_safetensors(tmp_dir) != 0)            rc = 1;
    if (rc == 0 && test_mistral_native_params_and_consolidated(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_packed_mxfp4_converted_format(tmp_dir) != 0)  rc = 1;
    if (rc == 0 && test_m5_default_min_p_sampling() != 0)             rc = 1;
    if (rc == 0 && test_tekken_tokenizer_and_v15_chat(tmp_dir) != 0)  rc = 1;
    if (rc == 0 && test_tekken_v15_tool_arg_replay_hardening(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_tekken_n4_v6_pretokenizer(tmp_dir) != 0)      rc = 1;
    if (rc == 0 && test_vision_cpu_preprocessing() != 0)              rc = 1;
    if (rc == 0 && test_fp64_m5_math_invariants() != 0)               rc = 1;
    if (rc == 0 && test_m5_svec_validation_and_wide_residual_math(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_m5_protocol_hardening(tmp_dir) != 0)          rc = 1;
    if (rc == 0 && test_m5_completion_bos_and_tool_arg_type_guard(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_m5_parallel_memoized_bpe_parity_and_speed(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_m5_json_depth_tool_call_guard(tmp_dir) != 0)             rc = 1;
    if (rc == 0 && test_m5_suffix_cycle_advancing_counter() != 0)                rc = 1;

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (rc != 0) return rc;

    std::printf("ALL M5 HOST TESTS PASSED.\n");
    return 0;
}
