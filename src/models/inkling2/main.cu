/*
 * Standalone CLI binary (build/inkling2_engine) for thinkingmachines/Inkling-2-Mini
 * supporting quality oracle logit dumps, layer checkpoints, solo benchmarks, and needles.
 */

#include "inkling2_config.h"
#include "inkling2_tokenizer.h"
#include "core/batch_cases.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct Ink2LogprobStepRecord {
    uint32_t step = 0u;
    int32_t  chosen_id = 0;
    double   chosen_logprob = 0.0;
    std::vector<std::pair<int32_t, double>> top_k;
};

static std::string ink2_json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

static Ink2LogprobStepRecord ink2_compute_step_logprobs(
    uint32_t step,
    const float* logits,
    uint32_t vocab_size,
    int32_t chosen_id,
    uint32_t top_k)
{
    Ink2LogprobStepRecord rec;
    rec.step = step;
    rec.chosen_id = chosen_id;
    const uint32_t k = std::min(std::max(1u, top_k), vocab_size);

    double max_v = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const double v = (double)logits[i];
        if (std::isfinite(v) && v > max_v) max_v = v;
    }
    double sum_exp = 0.0;
    if (std::isfinite(max_v)) {
        for (uint32_t i = 0u; i < vocab_size; ++i) {
            const double v = (double)logits[i];
            if (std::isfinite(v)) sum_exp += std::exp(v - max_v);
        }
    }
    const double lse = (sum_exp > 0.0 && std::isfinite(max_v))
        ? (max_v + std::log(sum_exp))
        : 0.0;

    auto safe_lp = [](double v) -> double {
        return std::isfinite(v) ? v : -1e9;
    };

    if (chosen_id >= 0 && (uint32_t)chosen_id < vocab_size && std::isfinite(logits[chosen_id])) {
        rec.chosen_logprob = safe_lp((double)logits[chosen_id] - lse);
    } else {
        rec.chosen_logprob = -1e9;
    }

    std::vector<std::pair<float, int32_t>> best;
    best.reserve(k);
    size_t worst_idx = 0u;
    auto is_better = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) -> bool {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    for (uint32_t i = 0u; i < vocab_size; ++i) {
        const float x = logits[i];
        if (!std::isfinite(x)) continue;
        const std::pair<float, int32_t> cand{x, (int32_t)i};
        if (best.size() < k) {
            best.push_back(cand);
            if (best.size() == k) {
                worst_idx = 0u;
                for (size_t j = 1u; j < best.size(); ++j) {
                    if (is_better(best[worst_idx], best[j])) worst_idx = j;
                }
            }
        } else if (is_better(cand, best[worst_idx])) {
            best[worst_idx] = cand;
            worst_idx = 0u;
            for (size_t j = 1u; j < best.size(); ++j) {
                if (is_better(best[worst_idx], best[j])) worst_idx = j;
            }
        }
    }
    std::sort(best.begin(), best.end(), is_better);
    rec.top_k.reserve(best.size());
    for (const auto& kv : best) {
        rec.top_k.emplace_back(kv.second, safe_lp((double)kv.first - lse));
    }
    return rec;
}

static bool ink2_write_logprobs_json(
    const char* path,
    const char* arch,
    uint32_t top_k,
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& generated_tokens,
    const std::string& generated_text,
    const std::vector<Ink2LogprobStepRecord>& steps)
{
    FILE* fp = std::fopen(path, "w");
    if (!fp) return false;
    std::fprintf(fp, "{\n");
    std::fprintf(fp, "  \"schema_version\": 1,\n");
    std::fprintf(fp, "  \"arch\": \"%s\",\n", arch);
    std::fprintf(fp, "  \"top_k\": %u,\n", top_k);
    std::fprintf(fp, "  \"prompt_token_ids\": [");
    for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
        std::fprintf(fp, "%s%d", i ? ", " : "", prompt_tokens[i]);
    }
    std::fprintf(fp, "],\n");
    std::fprintf(fp, "  \"generated_token_ids\": [");
    for (size_t i = 0u; i < generated_tokens.size(); ++i) {
        std::fprintf(fp, "%s%d", i ? ", " : "", generated_tokens[i]);
    }
    std::fprintf(fp, "],\n");
    std::fprintf(fp, "  \"generated_text\": \"%s\",\n", ink2_json_escape_str(generated_text).c_str());
    std::fprintf(fp, "  \"steps\": [\n");
    for (size_t s = 0u; s < steps.size(); ++s) {
        const auto& st = steps[s];
        std::fprintf(fp, "    {\"step\": %u, \"chosen_id\": %d, \"chosen_logprob\": %.6f, \"top_k\": [",
                     st.step, st.chosen_id, st.chosen_logprob);
        for (size_t j = 0u; j < st.top_k.size(); ++j) {
            std::fprintf(fp, "%s[%d, %.6f]", j ? ", " : "", st.top_k[j].first, st.top_k[j].second);
        }
        std::fprintf(fp, "]}%s\n", (s + 1u < steps.size()) ? "," : "");
    }
    std::fprintf(fp, "  ]\n");
    std::fprintf(fp, "}\n");
    const bool ok = (std::ferror(fp) == 0);
    std::fclose(fp);
    return ok;
}

static bool parse_ids_str(const std::string& s, std::vector<int32_t>& out) {
    out.clear();
    const char* p = s.c_str();
    while (*p) {
        while (*p && (std::isspace((unsigned char)*p) || *p == ',' || *p == '[' || *p == ']' || *p == ';')) {
            ++p;
        }
        if (!*p) break;
        char* end = nullptr;
        long v = std::strtol(p, &end, 10);
        if (end == p) return false;
        out.push_back((int32_t)v);
        p = end;
    }
    return !out.empty();
}

static std::vector<int32_t> read_ids_file(const std::string& path) {
    std::vector<int32_t> ids;
    std::ifstream ifs(path);
    if (!ifs) return ids;
    std::stringstream ss;
    ss << ifs.rdbuf();
    parse_ids_str(ss.str(), ids);
    return ids;
}

static std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::strtoul(tok.c_str(), nullptr, 10));
    }
    return out;
}

int main(int argc, char** argv) {
    std::string model_dir = "models/Inkling-2-Mini";
    std::string ids_str;
    std::string ids_file;
    std::string batch_cases_path;
    std::string eval_pos_csv;
    std::string dump_logits_path;
    std::string dump_logprobs_path;
    std::string dump_tokens_path;
    std::string bench_json_path;
    uint32_t max_tokens = 32u;
    uint32_t max_ctx = 16384u;
    uint32_t prefill_chunk = 1024u;
    uint32_t logprobs_top_k = 20u;
    bool greedy = true;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0u;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    uint64_t rng_seed = 42ull;
    bool dump_layer_debug = false;
    bool kv_fp8 = false;
    Inkling2DenseMode dense_mode = INK2_DENSE_BF16;
    bool use_dspark = false;
    Inkling2DSparkQuant dspark_quant = INK2_DSPARK_FP8;
    Inkling2DraftVocabMode draft_vocab_mode = INK2_DRAFT_VOCAB_AUTO;
    uint32_t draft_vocab_limit = 0u;
    bool draft_vocab_auto = true;
    bool use_suffix = true;
    bool force_suffix_loop = false;
    bool enable_vision = false;
    bool vision_fp8 = false;
    std::vector<std::string> steering_vec_paths;
    float steer_proj = 0.0f;
    float steer_add = 0.0f;
    bool steer_prefill = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_arg = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) return false;
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model" && need_arg(model_dir)) {}
        else if (a == "--token-ids" && need_arg(ids_str)) {}
        else if (a == "--token-ids-file" && need_arg(ids_file)) {}
        else if (a == "--batch-cases" && need_arg(batch_cases_path)) {}
        else if (a == "--eval-positions" && need_arg(eval_pos_csv)) {}
        else if (a == "--dump-logits" && need_arg(dump_logits_path)) {}
        else if (a == "--dump-logprobs" && need_arg(dump_logprobs_path)) {}
        else if (a == "--logprobs-top-k" && need_arg(val)) {
            unsigned long v = std::strtoul(val.c_str(), nullptr, 10);
            if (v < 1ul) v = 1ul;
            if (v > 64ul) v = 64ul;
            logprobs_top_k = (uint32_t)v;
        }
        else if (a == "--dump-tokens" && need_arg(dump_tokens_path)) {}
        else if (a == "--bench-json" && need_arg(bench_json_path)) {}
        else if (a == "--max-tokens" && need_arg(val)) max_tokens = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--max-ctx" && need_arg(val)) max_ctx = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--prefill-chunk" && need_arg(val)) prefill_chunk = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--greedy") { greedy = true; temperature = 0.0f; }
        else if ((a == "--temperature" || a == "--temp") && need_arg(val)) {
            temperature = std::strtof(val.c_str(), nullptr);
            greedy = (temperature <= 0.0f);
        }
        else if (a == "--top-p" && need_arg(val)) top_p = std::strtof(val.c_str(), nullptr);
        else if (a == "--top-k" && need_arg(val)) top_k = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--min-p" && need_arg(val)) min_p = std::strtof(val.c_str(), nullptr);
        else if (a == "--presence-penalty" && need_arg(val)) presence_penalty = std::strtof(val.c_str(), nullptr);
        else if (a == "--seed" && need_arg(val)) rng_seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (a == "--steering-vec" && need_arg(val)) steering_vec_paths.push_back(val);
        else if (a == "--steering-proj" && need_arg(val)) steer_proj = std::strtof(val.c_str(), nullptr);
        else if (a == "--steering-add" && need_arg(val)) steer_add = std::strtof(val.c_str(), nullptr);
        else if (a == "--steering-prefill") steer_prefill = true;
        else if (a == "--debug-layers") dump_layer_debug = true;
        else if (a == "--kv-fp8") kv_fp8 = true;
        else if (a == "--kv-bf16") kv_fp8 = false;
        else if (a == "--dense-bf16") dense_mode = INK2_DENSE_BF16;
        else if (a == "--dense-fp8") dense_mode = INK2_DENSE_FP8;
        else if (a == "--dense-nvfp4-attn") dense_mode = INK2_DENSE_NVFP4_ATTN;
        else if (a == "--dense-int8") dense_mode = INK2_DENSE_INT8;
        else if (a == "--dspark") use_dspark = true;
        else if (a == "--dspark-bf16") { use_dspark = true; dspark_quant = INK2_DSPARK_BF16; }
        else if (a == "--dspark-fp8") { use_dspark = true; dspark_quant = INK2_DSPARK_FP8; }
        else if (a == "--dspark-nvfp4") { use_dspark = true; dspark_quant = INK2_DSPARK_NVFP4; }
        else if (a == "--draft-vocab" && need_arg(val)) {
            if (val == "auto") {
                draft_vocab_mode  = INK2_DRAFT_VOCAB_AUTO;
                draft_vocab_limit = 0u;
                draft_vocab_auto  = true;
            } else if (val == "ascii") {
                draft_vocab_mode  = INK2_DRAFT_VOCAB_ASCII;
                draft_vocab_limit = 0u;
                draft_vocab_auto  = true;
            } else if (val == "65536") {
                draft_vocab_mode  = INK2_DRAFT_VOCAB_65536;
                draft_vocab_limit = 65536u;
                draft_vocab_auto  = true;
            } else if (val == "32768") {
                draft_vocab_mode  = INK2_DRAFT_VOCAB_32768;
                draft_vocab_limit = 32768u;
                draft_vocab_auto  = true;
            } else if (val == "full") {
                draft_vocab_mode  = INK2_DRAFT_VOCAB_FULL;
                draft_vocab_limit = INK2_VOCAB_UNPADDED;
                draft_vocab_auto  = false;
            } else {
                std::fprintf(stderr, "Invalid --draft-vocab: %s (expected auto|ascii|65536|32768|full)\n", val.c_str());
                return 2;
            }
        }
        else if (a == "--vision") { enable_vision = true; }
        else if (a == "--no-vision") { enable_vision = false; }
        else if (a == "--vision-fp8") { enable_vision = true; vision_fp8 = true; }
        else if (a == "--vision-bf16") { enable_vision = true; vision_fp8 = false; }
        else if (a == "--suffix-spec") { use_suffix = true; force_suffix_loop = true; }
        else if (a == "--no-suffix" || a == "--no-suffix-spec") { use_suffix = false; }
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                "Usage: %s --model <dir> (--token-ids <csv> | --token-ids-file <file> | --batch-cases <json>) [options]\n"
                "  --batch-cases <json>     Load weights once and run multi-case JSON manifest sequentially with full state resets\n"
                "  --max-tokens <N>         Maximum new tokens to generate (default: 32)\n"
                "  --max-ctx <N>            Maximum context length (default: 16384)\n"
                "  --prefill-chunk <N>      Prefill chunk size (default: 1024)\n"
                "  --greedy                 Greedy argmax decoding (default)\n"
                "  --temp / --temperature   Sampling temperature (0 = greedy)\n"
                "  --top-p <float>          Top-p nucleus sampling threshold (default: 1.0)\n"
                "  --top-k <int>            Top-k sampling cutoff (0 = disabled)\n"
                "  --min-p <float>          Min-p probability cutoff (default: 0.0)\n"
                "  --dump-logits <path>     Dump FP32 logits at --eval-positions\n"
                "  --dump-logprobs <path>   Write per-step exact FP64 top-K logprobs JSON\n"
                "  --logprobs-top-k <K>     Top-K entries per step for --dump-logprobs (1..64, default: 20)\n"
                "  --dump-tokens <path>     Write generated token IDs to file\n"
                "  --bench-json <path>      Write benchmark metrics and generated_token_ids JSON\n",
                argv[0]);
            return 0;
        }
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    const bool batch_cases_mode = !batch_cases_path.empty();
    sparkles::BatchCasesManifest batch_manifest{};
    sparkles::Inkling2Tokenizer tok;
    bool tok_loaded = false;

    std::vector<int32_t> prompt;
    if (batch_cases_mode) {
        std::string merr;
        if (!sparkles::load_batch_cases_manifest(batch_cases_path, batch_manifest, &merr)) {
            std::fprintf(stderr, "Error: %s\n", merr.c_str());
            return 2;
        }
        tok_loaded = tok.load(model_dir);
        size_t max_case_need = 0u;
        for (size_t ci = 0u; ci < batch_manifest.cases.size(); ++ci) {
            auto& c = batch_manifest.cases[ci];
            if (!c.has_token_ids) {
                if (!tok_loaded) {
                    std::fprintf(stderr,
                                 "Error: cases[%zu] ('%s') uses 'prompt' without 'token_ids', "
                                 "but Inkling2 tokenizer could not be loaded from %s\n",
                                 ci, c.name.c_str(), model_dir.c_str());
                    return 2;
                }
                if (c.raw_prompt) {
                    c.token_ids = tok.encode(c.prompt, /*allow_special=*/true);
                } else {
                    sparkles::ChatMessage user_msg{};
                    user_msg.role = "user";
                    user_msg.content = c.prompt;
                    c.token_ids = tok.apply_chat_template({user_msg}).token_ids;
                }
                if (c.token_ids.empty()) {
                    std::fprintf(stderr, "Error: cases[%zu] ('%s') prompt produced zero tokens\n",
                                 ci, c.name.c_str());
                    return 2;
                }
                c.has_token_ids = true;
            }
            const uint32_t c_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            max_case_need = std::max(max_case_need, c.token_ids.size() + (size_t)c_max_tok + 64u);
        }
        if (max_case_need > max_ctx) {
            max_ctx = (uint32_t)max_case_need;
        }
        prompt = batch_manifest.cases[0].token_ids;
    } else {
        if (ids_file.empty() && ids_str.empty()) {
            std::fprintf(stderr, "Usage: inkling2_engine --model <dir> (--token-ids <csv> | --token-ids-file <file> | --batch-cases <json>) [--max-tokens N]\n");
            return 2;
        }

        if (!ids_file.empty()) {
            prompt = read_ids_file(ids_file);
            if (prompt.empty()) {
                std::fprintf(stderr, "Empty token-ids-file: %s\n", ids_file.c_str());
                return 2;
            }
        } else {
            if (!parse_ids_str(ids_str, prompt) || prompt.empty()) {
                std::fprintf(stderr, "Failed to parse --token-ids: %s\n", ids_str.c_str());
                return 2;
            }
        }

        if (prompt.size() + max_tokens + 64u > max_ctx) {
            max_ctx = (uint32_t)(prompt.size() + max_tokens + 64u);
        }
    }

    Inkling2RuntimeOptions opts{};
    opts.max_batch = 1u;
    opts.max_ctx = max_ctx;
    opts.prefill_chunk = prefill_chunk;
    opts.paged_kv = false;
    opts.kv_fp8 = kv_fp8;
    opts.dense_mode = dense_mode;
    opts.use_dspark = use_dspark;
    opts.dspark_quant = dspark_quant;
    opts.draft_vocab_mode = draft_vocab_mode;
    opts.draft_vocab_limit = draft_vocab_limit;
    opts.draft_vocab_auto = draft_vocab_auto;
    opts.use_suffix = use_suffix;
    opts.enable_vision = enable_vision;
    opts.vision_fp8 = vision_fp8;
    opts.steering_vec_paths = steering_vec_paths;

    double load_s = 0.0;
    Inkling2Engine* eng = inkling2_engine_create(model_dir.c_str(), &opts, &load_s);
    if (!eng) return 1;
    if (!steering_vec_paths.empty() && (steer_proj != 0.0f || steer_add != 0.0f)) {
        inkling2_engine_set_slot_steering(eng, 0u, 0, steer_proj, steer_add, true, steer_prefill);
    }

    if (batch_cases_mode) {
        double warmup_ms = 0.0;
        (void)inkling2_engine_warmup_serving_graphs(eng, &warmup_ms);
        const bool base_use_suffix = inkling2_engine_use_suffix(eng);
        std::vector<sparkles::BatchCaseResult> case_results;
        case_results.reserve(batch_manifest.cases.size());

        std::printf("load_s: %.4f\n", load_s);
        for (size_t ci = 0u; ci < batch_manifest.cases.size(); ++ci) {
            const auto& c = batch_manifest.cases[ci];
            const uint32_t case_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            const uint32_t case_lp_k    = c.has_logprobs_top_k ? c.logprobs_top_k : logprobs_top_k;

            bool case_greedy = greedy;
            float case_temp  = temperature;
            if (c.has_temp) {
                case_temp = c.temp;
                if (!c.has_greedy) case_greedy = (case_temp <= 0.0f);
            }
            if (c.has_greedy) {
                case_greedy = c.greedy;
                if (case_greedy) case_temp = 0.0f;
            }

            Inkling2SamplingParams case_sp{};
            case_sp.temperature      = case_greedy ? 0.0f : case_temp;
            case_sp.top_p            = c.has_top_p ? c.top_p : top_p;
            case_sp.top_k            = c.has_top_k ? c.top_k : top_k;
            case_sp.min_p            = c.has_min_p ? c.min_p : min_p;
            case_sp.presence_penalty = c.has_presence_penalty ? c.presence_penalty : presence_penalty;
            case_sp.seed             = c.has_seed ? c.seed : rng_seed;

            const bool case_use_dspark = use_dspark && !(c.has_no_dspark && c.no_dspark);
            const bool case_use_suffix = base_use_suffix && !(c.has_no_suffix && c.no_suffix);
            const bool case_use_spec   = case_use_dspark || (force_suffix_loop && case_use_suffix);
            inkling2_engine_set_use_suffix(eng, case_use_suffix);

            /* Full clean state reset before every case */
            inkling2_engine_reset_session(eng, 0u);
            inkling2_engine_sync_stream(eng);

            const auto t_wall0 = std::chrono::steady_clock::now();
            int32_t next_tok = 0;
            const bool want_first_tok = (!c.prefill_only && case_max_tok > 0u);
            Inkling2SamplingParams prefill_sp = case_sp;
            prefill_sp.presence_reset = true;
            prefill_sp.counter        = 0ull;

            const auto t_pref0 = std::chrono::steady_clock::now();
            if (!inkling2_engine_prefill_chunk_ex(eng, 0u, c.token_ids.data(), (uint32_t)c.token_ids.size(),
                                                  want_first_tok, &prefill_sp,
                                                  want_first_tok ? &next_tok : nullptr,
                                                  case_use_dspark && want_first_tok)) {
                inkling2_engine_set_use_suffix(eng, base_use_suffix);
                std::fprintf(stderr, "Batch case %zu ('%s') prefill failed\n", ci, c.name.c_str());
                inkling2_engine_free(eng);
                return 1;
            }
            inkling2_engine_sync_stream(eng);
            const double case_prefill_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_pref0).count();

            std::vector<int32_t> generated;
            if (want_first_tok) generated.push_back(next_tok);

            Inkling2SamplingParams dec_sp = case_sp;
            dec_sp.presence_reset = false;
            dec_sp.counter        = 1ull;
            uint32_t slot0 = 0u;
            uint32_t decode_steps = 0u;

            const auto t_dec0 = std::chrono::steady_clock::now();
            if (want_first_tok) {
                if (case_use_spec) {
                    if (case_use_suffix) {
                        inkling2_engine_suffix_reset_slot(eng, 0u);
                        inkling2_engine_suffix_observe_slot(eng, 0u, 0, c.token_ids.data(), (uint32_t)c.token_ids.size());
                    }
                    while (generated.size() < case_max_tok && next_tok != INK2_EOS_ID) {
                        const uint32_t rem = case_max_tok - (uint32_t)generated.size();
                        int32_t emit_buf[16] = {};
                        uint32_t cnt = 0u;
                        uint64_t sd = 0ull, sa = 0ull;
                        if (!inkling2_engine_spec_step_slot0(eng, next_tok, rem, emit_buf, &cnt, &sd, &sa, &dec_sp,
                                                             nullptr, nullptr, case_use_dspark)) {
                            inkling2_engine_set_use_suffix(eng, base_use_suffix);
                            std::fprintf(stderr, "Batch case %zu ('%s') spec decode failed\n", ci, c.name.c_str());
                            inkling2_engine_free(eng);
                            return 1;
                        }
                        bool hit_eos = false;
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            generated.push_back(emit_buf[k]);
                            ++decode_steps;
                            dec_sp.counter += 1ull;
                            next_tok = emit_buf[k];
                            if (next_tok == INK2_EOS_ID) { hit_eos = true; break; }
                        }
                        if (hit_eos) break;
                    }
                } else {
                    for (uint32_t step = 1u; step < case_max_tok; ++step) {
                        if (next_tok == INK2_EOS_ID) break;
                        int32_t cur = next_tok;
                        if (!inkling2_engine_decode_slots(eng, 1u, &slot0, &cur, &dec_sp, &next_tok)) {
                            inkling2_engine_set_use_suffix(eng, base_use_suffix);
                            std::fprintf(stderr, "Batch case %zu ('%s') decode failed\n", ci, c.name.c_str());
                            inkling2_engine_free(eng);
                            return 1;
                        }
                        generated.push_back(next_tok);
                        ++decode_steps;
                        dec_sp.counter += 1ull;
                    }
                }
                inkling2_engine_sync_stream(eng);
            }
            const double case_decode_ms = want_first_tok
                ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count()
                : 0.0;

            if (!c.dump_tokens.empty()) {
                FILE* tf = std::fopen(c.dump_tokens.c_str(), "w");
                if (!tf) {
                    inkling2_engine_set_use_suffix(eng, base_use_suffix);
                    std::fprintf(stderr, "Failed to open dump_tokens file for case '%s': %s\n",
                                 c.name.c_str(), c.dump_tokens.c_str());
                    inkling2_engine_free(eng);
                    return 1;
                }
                for (size_t i = 0u; i < generated.size(); ++i) {
                    std::fprintf(tf, "%s%d", i ? " " : "", generated[i]);
                }
                if (!generated.empty()) std::fprintf(tf, "\n");
                std::fclose(tf);
            }

            if (!c.dump_logprobs.empty()) {
                std::vector<Ink2LogprobStepRecord> lp_steps;
                if (!generated.empty()) {
                    std::vector<int32_t> full_seq;
                    full_seq.reserve(c.token_ids.size() + generated.size() - 1u);
                    full_seq.insert(full_seq.end(), c.token_ids.begin(), c.token_ids.end());
                    for (size_t i = 0u; i + 1u < generated.size(); ++i) {
                        full_seq.push_back(generated[i]);
                    }
                    std::vector<uint32_t> lp_eval_pos(generated.size());
                    const uint32_t base_pos = (uint32_t)(c.token_ids.size() - 1u);
                    for (size_t i = 0u; i < generated.size(); ++i) {
                        lp_eval_pos[i] = base_pos + (uint32_t)i;
                    }
                    std::vector<float> lp_logits((size_t)generated.size() * INK2_VOCAB_UNPADDED);
                    if (!inkling2_engine_eval_logits(
                            eng,
                            full_seq.data(),
                            (uint32_t)full_seq.size(),
                            lp_eval_pos.data(),
                            (uint32_t)lp_eval_pos.size(),
                            lp_logits.data(),
                            nullptr,
                            false)) {
                        inkling2_engine_set_use_suffix(eng, base_use_suffix);
                        std::fprintf(stderr, "Failed to evaluate per-step logits for case '%s'\n", c.name.c_str());
                        inkling2_engine_free(eng);
                        return 1;
                    }
                    lp_steps.reserve(generated.size());
                    for (size_t s = 0u; s < generated.size(); ++s) {
                        const float* row = lp_logits.data() + s * INK2_VOCAB_UNPADDED;
                        lp_steps.push_back(ink2_compute_step_logprobs(
                            (uint32_t)s, row, INK2_VOCAB_UNPADDED, generated[s], case_lp_k));
                    }
                }
                const std::string gen_text = tok_loaded ? tok.decode(generated, /*skip_special=*/false) : std::string();
                if (!ink2_write_logprobs_json(
                        c.dump_logprobs.c_str(),
                        "inkling2",
                        case_lp_k,
                        c.token_ids,
                        generated,
                        gen_text,
                        lp_steps)) {
                    inkling2_engine_set_use_suffix(eng, base_use_suffix);
                    std::fprintf(stderr, "Failed to write dump_logprobs JSON for case '%s' to %s\n",
                                 c.name.c_str(), c.dump_logprobs.c_str());
                    inkling2_engine_free(eng);
                    return 1;
                }
            }

            inkling2_engine_set_use_suffix(eng, base_use_suffix);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_wall0).count();

            sparkles::BatchCaseResult res{};
            res.name          = c.name;
            res.prompt_tokens = (uint32_t)c.token_ids.size();
            res.gen_tokens    = (uint32_t)generated.size();
            res.prefill_ms    = case_prefill_ms;
            res.prefill_tok_s = (case_prefill_ms > 0.0)
                ? (1000.0 * (double)c.token_ids.size() / case_prefill_ms) : 0.0;
            res.decode_ms     = case_decode_ms;
            res.decode_tok_s  = (case_decode_ms > 0.0)
                ? (1000.0 * (double)decode_steps / case_decode_ms) : 0.0;
            res.wall_ms       = wall_ms;
            res.tokens        = std::move(generated);
            std::printf("case[%zu] %s: prompt=%u gen=%u prefill=%.2fms (%.1f tok/s) decode=%.2fms (%.1f tok/s) wall=%.2fms\n",
                        ci, res.name.c_str(), res.prompt_tokens, res.gen_tokens,
                        res.prefill_ms, res.prefill_tok_s, res.decode_ms, res.decode_tok_s, res.wall_ms);
            case_results.push_back(std::move(res));
        }

        const std::string summary_path = !batch_manifest.summary_out.empty()
            ? batch_manifest.summary_out : bench_json_path;
        if (!summary_path.empty()) {
            if (!sparkles::write_batch_cases_summary_json(summary_path, "inkling2", load_s, case_results)) {
                std::fprintf(stderr, "Failed to write batch-cases summary JSON to %s\n", summary_path.c_str());
                inkling2_engine_free(eng);
                return 1;
            }
        }
        inkling2_engine_free(eng);
        return 0;
    }

    std::vector<uint32_t> eval_pos = parse_csv_u32(eval_pos_csv);
    int32_t next_tok = 0;

    auto t_pref0 = std::chrono::steady_clock::now();
    if (!eval_pos.empty() && !dump_logits_path.empty()) {
        std::vector<float> logits((size_t)eval_pos.size() * INK2_VOCAB_UNPADDED);
        if (!inkling2_engine_eval_logits(eng, prompt.data(), (uint32_t)prompt.size(),
                                         eval_pos.data(), (uint32_t)eval_pos.size(),
                                         logits.data(), &next_tok, dump_layer_debug)) {
            inkling2_engine_free(eng);
            return 1;
        }
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write((const char*)logits.data(), (std::streamsize)(logits.size() * sizeof(float)));
        ofs.close();
    } else {
        Inkling2SamplingParams sp{};
        sp.temperature = greedy ? 0.0f : temperature;
        sp.top_p = top_p;
        sp.top_k = top_k;
        sp.min_p = min_p;
        sp.presence_penalty = presence_penalty;
        sp.presence_reset = true;
        sp.seed = rng_seed;
        if (!inkling2_engine_prefill_chunk(eng, 0u, prompt.data(), (uint32_t)prompt.size(),
                                           true, &sp, &next_tok)) {
            inkling2_engine_free(eng);
            return 1;
        }
    }
    auto t_pref1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_pref1 - t_pref0).count();

    std::vector<int32_t> generated;
    if (max_tokens > 0u) generated.push_back(next_tok);

    Inkling2SamplingParams sp{};
    sp.temperature = greedy ? 0.0f : temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.min_p = min_p;
    sp.presence_penalty = presence_penalty;
    sp.presence_reset = false;
    sp.seed = rng_seed;
    sp.counter = 1ull;
    uint32_t slot0 = 0u;
    auto t_dec0 = std::chrono::steady_clock::now();
    uint32_t decode_steps = 0u;
    uint64_t spec_cycles = 0ull, spec_drafted = 0ull, spec_accepted = 0ull, spec_emitted = 0ull;
    double total_draft_ms = 0.0, total_verify_ms = 0.0;

    if (use_dspark || force_suffix_loop) {
        if (use_suffix) {
            inkling2_engine_suffix_reset_slot(eng, 0u);
            inkling2_engine_suffix_observe_slot(eng, 0u, 0, prompt.data(), (uint32_t)prompt.size());
        }
        while (generated.size() < max_tokens && next_tok != INK2_EOS_ID) {
            const uint32_t rem = max_tokens - (uint32_t)generated.size();
            int32_t emit_buf[16] = {};
            uint32_t cnt = 0u;
            uint64_t sd = 0ull, sa = 0ull;
            double d_ms = 0.0, v_ms = 0.0;
            if (!inkling2_engine_spec_step_slot0(eng, next_tok, rem, emit_buf, &cnt, &sd, &sa, &sp, &d_ms, &v_ms, use_dspark)) {
                inkling2_engine_free(eng);
                return 1;
            }
            if (sd > 0ull) {
                ++spec_cycles;
                spec_drafted += sd;
                spec_accepted += sa;
                spec_emitted += cnt;
                total_draft_ms += d_ms;
                total_verify_ms += v_ms;
            }
            bool hit_eos = false;
            for (uint32_t i = 0u; i < cnt; ++i) {
                generated.push_back(emit_buf[i]);
                ++decode_steps;
                sp.counter += 1ull;
                next_tok = emit_buf[i];
                if (next_tok == INK2_EOS_ID) { hit_eos = true; break; }
            }
            if (hit_eos) break;
        }
        inkling2_engine_sync_stream(eng);
    } else {
        for (uint32_t step = 1u; step < max_tokens; ++step) {
            if (next_tok == INK2_EOS_ID) break;
            int32_t cur = next_tok;
            if (!inkling2_engine_decode_slots(eng, 1u, &slot0, &cur, &sp, &next_tok)) {
                inkling2_engine_free(eng);
                return 1;
            }
            generated.push_back(next_tok);
            ++decode_steps;
            sp.counter += 1ull;
        }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    double decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    double gpu_gb = inkling2_engine_gpu_allocated_gb(eng);
    double avg_acc_cycle = (spec_cycles > 0ull) ? ((double)spec_emitted / (double)spec_cycles) : 0.0;
    double avg_draft_ms  = (spec_cycles > 0ull) ? (total_draft_ms / (double)spec_cycles) : 0.0;
    double avg_verify_ms = (spec_cycles > 0ull) ? (total_verify_ms / (double)spec_cycles) : 0.0;

    std::printf("load_s: %.4f\n", load_s);
    std::printf("gpu_gb: %.4f\n", gpu_gb);
    std::printf("prefill_tokens: %zu\n", prompt.size());
    std::printf("prefill_ms: %.3f\n", prefill_ms);
    std::printf("decode_tokens: %u\n", decode_steps);
    std::printf("decode_ms: %.3f\n", decode_ms);
    if (use_dspark || force_suffix_loop) {
        std::printf("spec_cycles: %llu\n", (unsigned long long)spec_cycles);
        std::printf("spec_drafted: %llu\n", (unsigned long long)spec_drafted);
        std::printf("spec_accepted: %llu\n", (unsigned long long)spec_accepted);
        std::printf("avg_accepted_per_cycle: %.3f\n", avg_acc_cycle);
        std::printf("draft_ms: %.3f\n", avg_draft_ms);
        std::printf("verify_ms: %.3f\n", avg_verify_ms);
        std::printf("suffix_cycles: %llu\n", (unsigned long long)inkling2_engine_slot0_suffix_cycles(eng));
        std::printf("chained16_cycles: %llu\n", (unsigned long long)inkling2_engine_slot0_chained16_cycles(eng));
        if (use_dspark) {
            std::printf("draft_vocab: %s\n", inkling2_draft_vocab_mode_name(inkling2_engine_draft_vocab_mode(eng)));
            std::printf("draft_vocab_base_limit: %u\n", inkling2_engine_draft_vocab_base_limit(eng));
            std::printf("draft_vocab_active_limit: %u\n", inkling2_engine_draft_vocab_active_limit(eng));
            std::printf("draft_vocab_escalations: %llu\n",
                        (unsigned long long)inkling2_engine_draft_vocab_escalations(eng));
        }
    }
    std::printf("generated_token_ids:");
    for (int32_t id : generated) std::printf(" %d", id);
    std::printf("\n");

    if (!dump_tokens_path.empty()) {
        FILE* tf = std::fopen(dump_tokens_path.c_str(), "w");
        if (!tf) {
            std::fprintf(stderr, "Failed to open --dump-tokens file %s\n", dump_tokens_path.c_str());
            inkling2_engine_free(eng);
            return 1;
        }
        for (size_t i = 0u; i < generated.size(); ++i) {
            std::fprintf(tf, "%s%d", i ? " " : "", generated[i]);
        }
        if (!generated.empty()) std::fprintf(tf, "\n");
        std::fclose(tf);
    }

    if (!dump_logprobs_path.empty()) {
        std::vector<Ink2LogprobStepRecord> lp_steps;
        if (!generated.empty()) {
            std::vector<int32_t> full_seq;
            full_seq.reserve(prompt.size() + generated.size() - 1u);
            full_seq.insert(full_seq.end(), prompt.begin(), prompt.end());
            for (size_t i = 0u; i + 1u < generated.size(); ++i) {
                full_seq.push_back(generated[i]);
            }
            std::vector<uint32_t> lp_eval_pos(generated.size());
            const uint32_t base_pos = (uint32_t)(prompt.size() - 1u);
            for (size_t i = 0u; i < generated.size(); ++i) {
                lp_eval_pos[i] = base_pos + (uint32_t)i;
            }
            std::vector<float> lp_logits((size_t)generated.size() * INK2_VOCAB_UNPADDED);
            if (!inkling2_engine_eval_logits(
                    eng,
                    full_seq.data(),
                    (uint32_t)full_seq.size(),
                    lp_eval_pos.data(),
                    (uint32_t)lp_eval_pos.size(),
                    lp_logits.data(),
                    nullptr,
                    false)) {
                std::fprintf(stderr, "Failed to evaluate per-step logits for --dump-logprobs\n");
                inkling2_engine_free(eng);
                return 1;
            }
            lp_steps.reserve(generated.size());
            for (size_t s = 0u; s < generated.size(); ++s) {
                const float* row = lp_logits.data() + s * INK2_VOCAB_UNPADDED;
                lp_steps.push_back(ink2_compute_step_logprobs(
                    (uint32_t)s, row, INK2_VOCAB_UNPADDED, generated[s], logprobs_top_k));
            }
        }
        std::string gen_text;
        sparkles::Inkling2Tokenizer tok;
        if (tok.load(model_dir)) {
            gen_text = tok.decode(generated, /*skip_special=*/false);
        }
        if (!ink2_write_logprobs_json(
                dump_logprobs_path.c_str(),
                "inkling2",
                logprobs_top_k,
                prompt,
                generated,
                gen_text,
                lp_steps)) {
            std::fprintf(stderr, "Failed to write --dump-logprobs JSON to %s\n", dump_logprobs_path.c_str());
            inkling2_engine_free(eng);
            return 1;
        }
    }

    if (!bench_json_path.empty()) {
        std::ofstream jf(bench_json_path);
        jf << "{\n"
           << "  \"load_s\": " << load_s << ",\n"
           << "  \"gpu_gb\": " << gpu_gb << ",\n"
           << "  \"prefill_tokens\": " << prompt.size() << ",\n"
           << "  \"prefill_ms\": " << prefill_ms << ",\n"
           << "  \"decode_tokens\": " << decode_steps << ",\n"
           << "  \"decode_ms\": " << decode_ms << ",\n";
        if (use_dspark || force_suffix_loop) {
            jf << "  \"spec_cycles\": " << spec_cycles << ",\n"
               << "  \"spec_drafted\": " << spec_drafted << ",\n"
               << "  \"spec_accepted\": " << spec_accepted << ",\n"
               << "  \"avg_accepted_per_cycle\": " << avg_acc_cycle << ",\n"
               << "  \"draft_ms\": " << avg_draft_ms << ",\n"
               << "  \"verify_ms\": " << avg_verify_ms << ",\n"
               << "  \"suffix_cycles\": " << inkling2_engine_slot0_suffix_cycles(eng) << ",\n"
               << "  \"chained16_cycles\": " << inkling2_engine_slot0_chained16_cycles(eng) << ",\n";
            if (use_dspark) {
                jf << "  \"draft_vocab\": \"" << inkling2_draft_vocab_mode_name(inkling2_engine_draft_vocab_mode(eng)) << "\",\n"
                   << "  \"draft_vocab_base_limit\": " << inkling2_engine_draft_vocab_base_limit(eng) << ",\n"
                   << "  \"draft_vocab_active_limit\": " << inkling2_engine_draft_vocab_active_limit(eng) << ",\n"
                   << "  \"draft_vocab_escalations\": " << inkling2_engine_draft_vocab_escalations(eng) << ",\n";
            }
        }
        jf << "  \"generated_token_ids\": [";
        for (size_t i = 0u; i < generated.size(); ++i) {
            if (i) jf << ", ";
            jf << generated[i];
        }
        jf << "]\n}\n";
    }

    inkling2_engine_free(eng);
    return 0;
}
