/*
 * Standalone SM121 CLI Runner for Muse-Glimmer-1.5-30B (`build/glimmer_engine`).
 *
 * Supports interactive prompt generation, deterministic token-ID parity runs,
 * offline schema v1 FP64 logprob vector dumps, multi-position FP32 logit dumps,
 * per-layer hidden-state debug probes, and structured benchmark JSON telemetry.
 */

#include "core/batch_cases.h"
#include "glimmer_config.h"
#include "glimmer_tokenizer.h"
#include "sparkles_json.h"

#include <cuda_runtime.h>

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

namespace {

std::string glimmer_json_escape_str(const std::string& s) {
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

GlimmerLogprobStep glimmer_compute_step_logprobs(
    uint32_t step,
    const float* logits,
    uint32_t vocab_size,
    int32_t chosen_id,
    uint32_t top_k)
{
    GlimmerLogprobStep rec;
    rec.step      = step;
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

bool glimmer_write_logprobs_json(
    const char* path,
    const char* arch,
    uint32_t top_k,
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& generated_tokens,
    const std::string& generated_text,
    const std::vector<GlimmerLogprobStep>& steps)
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
    std::fprintf(fp, "  \"generated_text\": \"%s\",\n", glimmer_json_escape_str(generated_text).c_str());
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

bool parse_ids_str(const std::string& s, std::vector<int32_t>& out) {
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

std::vector<int32_t> read_ids_file(const std::string& path) {
    std::vector<int32_t> ids;
    std::ifstream ifs(path);
    if (!ifs) return ids;
    std::stringstream ss;
    ss << ifs.rdbuf();
    parse_ids_str(ss.str(), ids);
    return ids;
}

std::vector<uint32_t> parse_csv_u32(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back((uint32_t)std::strtoul(tok.c_str(), nullptr, 10));
    }
    return out;
}

void read_uma_meminfo_gb(double& total_gb, double& avail_gb) {
    total_gb = -1.0;
    avail_gb = -1.0;
    std::ifstream ifs("/proc/meminfo");
    if (!ifs) return;
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            unsigned long long kb = 0ull;
            if (std::sscanf(line.c_str() + 9, "%llu", &kb) == 1) {
                total_gb = (double)kb / (1024.0 * 1024.0);
            }
        } else if (line.rfind("MemAvailable:", 0) == 0) {
            unsigned long long kb = 0ull;
            if (std::sscanf(line.c_str() + 13, "%llu", &kb) == 1) {
                avail_gb = (double)kb / (1024.0 * 1024.0);
            }
        }
    }
}

void print_usage(const char* prog) {
    std::fprintf(stderr,
        "Usage: %s --model <hf_model_dir> [options]\n"
        "  --tokenizer <path>        Tokenizer directory (default: --model)\n"
        "  --prompt <text>           Prompt text (default: \"Hello, Muse-Glimmer!\")\n"
        "  --raw-prompt              Encode prompt directly without chat template\n"
        "  --token-ids <csv>         Deterministic comma/space-separated prompt token IDs\n"
        "  --token-ids-file <path>   Read deterministic prompt token IDs from file\n"
        "  --max-tokens <N>          Max tokens to generate (default: 64)\n"
        "  --max-ctx <N>             Context window (default: 8192; auto-grows if needed)\n"
        "  --prefill-chunk <N>       Prefill chunk size (default: 1024)\n"
        "  --greedy                  Greedy argmax decoding (temperature=0, min_p=0, top_p=1, top_k=0)\n"
        "  --temperature <f>         Sampling temperature (0 = greedy)\n"
        "  --top-k <N>               Top-k cutoff (default: 0 = disabled)\n"
        "  --top-p <f>               Nucleus top-p cutoff (default: 1.0)\n"
        "  --min-p <f>               Min-p probability cutoff (default: 0.0)\n"
        "  --presence-penalty <f>    Presence penalty (default: 0.0)\n"
        "  --seed <u64>              RNG seed for stochastic sampling (default: 42)\n"
        "  --no-vision               Disable multimodal vision encoder\n"
        "  --no-cuda-graph           Disable decode CUDA graphs\n"
        "  --no-tma-prefill          Disable SM121 2-term NVFP4 Early-TMA prefill\n"
        "  --no-lm-head-q2           Disable exact 2-stage Q2 greedy lm_head screening\n"
        "  --kv-nvfp4                Enable QAD unit-scale NVFP4 KV cache on 13 full NoPE layers\n"
        "  --dflash2-dir <path>      Path to DFlash-2 assistant checkpoint (alias: --draft-model)\n"
        "  --no-dflash2              Disable DFlash-2 speculative decoding (skips sibling auto-discovery)\n"
        "  --no-suffix               Disable hybrid CPU SuffixIndex speculative boost\n"
        "  --dflash2-draft-len <K>   Max DFlash-2 draft tokens per round (0 = auto 15, max 15)\n"
        "  --dump-tokens <path>      Write generated token IDs to file\n"
        "  --dump-logprobs <json>    Write per-step exact FP64 top-K logprobs JSON (schema v1)\n"
        "  --logprobs-top-k <K>      Top-K entries per step for --dump-logprobs (1..64, default: 20)\n"
        "  --eval-positions <csv>    Prompt token positions for --dump-logits\n"
        "  --dump-logits <bin>       Save FP32 logits [num_eval, vocab] (or [vocab]) to binary file\n"
        "  --debug-layers            Emit per-layer hidden-state L2/RMS/max-abs/head4 debug probes\n"
        "  --bench-json <path>       Write structured benchmark & memory telemetry JSON\n"
        "  --batch-cases <json>      Load model once and run all cases from JSON manifest\n",
        prog);
}

/* Optional Glimmer-specific per-case fields layered atop sparkles::BatchCaseSpec. */
struct GlimmerBatchCaseExtras {
    std::vector<uint32_t> eval_positions;
    std::string           dump_logits;
    bool                  no_lm_head_q2     = false;
    uint32_t              dflash2_draft_len = 0u;
    bool                  ignore_eos        = false;
};

struct GlimmerBatchCaseTelemetry {
    uint32_t decode_tokens        = 0u;
    bool     dflash2_used         = false;
    uint64_t dflash2_rounds       = 0ull;
    uint64_t dflash2_drafted      = 0ull;
    uint64_t dflash2_accepted     = 0ull;
    double   dflash2_avg_accepted = 0.0;
    double   dflash2_draft_ms     = 0.0;
    double   dflash2_verify_ms    = 0.0;
    uint64_t suffix_hits          = 0ull;
    uint64_t suffix_accepted      = 0ull;
    bool     prefill_only         = false;
    uint64_t q2_fallbacks         = 0ull;
};

struct GlimmerEngineGuard {
    GlimmerEngine* eng = nullptr;
    ~GlimmerEngineGuard() {
        if (eng) {
            glimmer_engine_unload_dflash2(eng);
            glimmer_engine_free(eng);
        }
    }
};

double safe_json_num(double v) {
    return std::isfinite(v) ? v : 0.0;
}

bool load_glimmer_batch_case_extras(
    const std::string& path,
    size_t expected_cases,
    std::vector<GlimmerBatchCaseExtras>& out_extras,
    std::string& err)
{
    out_extras.assign(expected_cases, GlimmerBatchCaseExtras{});
    std::ifstream ifs(path);
    if (!ifs) return true;
    std::ostringstream buf;
    buf << ifs.rdbuf();
    sparkles::JsonValue root;
    if (!sparkles::JsonParser::parse(buf.str(), root, nullptr)) return true;

    const sparkles::JsonValue* cases_val = root.is_array() ? &root : root.get("cases");
    if (!cases_val || !cases_val->is_array()) return true;

    const size_t n = std::min(expected_cases, cases_val->arr.size());
    for (size_t i = 0u; i < n; ++i) {
        const sparkles::JsonValue& item = cases_val->arr[i];
        if (!item.is_object()) continue;
        GlimmerBatchCaseExtras& ex = out_extras[i];
        ex.dump_logits   = item.str_or("dump_logits", "");
        ex.no_lm_head_q2 = item.bool_or("no_lm_head_q2", false);
        ex.ignore_eos    = item.bool_or("ignore_eos", false);

        if (const auto* v = item.get("dflash2_draft_len"); v && !v->is_null()) {
            int64_t iv = 0;
            if (!v->try_int64(iv) || iv < 0 || iv > 15) {
                err = "cases[" + std::to_string(i) + "] has invalid dflash2_draft_len (expected 0..15)";
                return false;
            }
            ex.dflash2_draft_len = (uint32_t)iv;
        }
        if (const auto* v = item.get("eval_positions"); v && !v->is_null()) {
            if (v->is_array()) {
                ex.eval_positions.reserve(v->arr.size());
                for (const auto& elem : v->arr) {
                    int64_t iv = 0;
                    if (!elem.try_int64(iv) || iv < 0) {
                        err = "cases[" + std::to_string(i) + "] has invalid eval_positions entry";
                        return false;
                    }
                    ex.eval_positions.push_back((uint32_t)iv);
                }
            } else if (v->is_string() && !v->sval.empty()) {
                ex.eval_positions = parse_csv_u32(v->sval);
            }
        }
    }
    return true;
}

std::vector<int32_t> tokenize_prompt_text(
    const sparkles::GlimmerTokenizer& tok,
    const GlimmerModelConfig& cfg,
    const std::string& prompt,
    bool raw_prompt)
{
    std::vector<int32_t> ids;
    if (raw_prompt) {
        if (cfg.bos_token_id >= 0) {
            ids.push_back(cfg.bos_token_id);
        }
        auto enc = tok.encode(prompt);
        ids.insert(ids.end(), enc.begin(), enc.end());
    } else {
        sparkles::ChatMessage user_msg{};
        user_msg.role    = "user";
        user_msg.content = prompt;
        ids = tok.apply_chat_template({user_msg}).token_ids;
    }
    return ids;
}

bool write_tokens_file(const std::string& path, const std::vector<int32_t>& generated) {
    FILE* tf = std::fopen(path.c_str(), "w");
    if (!tf) return false;
    for (size_t i = 0u; i < generated.size(); ++i) {
        std::fprintf(tf, "%s%d", i ? " " : "", generated[i]);
    }
    if (!generated.empty()) std::fprintf(tf, "\n");
    const bool ok = (std::ferror(tf) == 0);
    std::fclose(tf);
    return ok;
}

bool dump_case_logprobs(
    GlimmerEngine* eng,
    const GlimmerModelConfig* cfg,
    const sparkles::GlimmerTokenizer& tok,
    bool tok_loaded,
    const std::string& dump_logprobs_path,
    uint32_t logprobs_top_k,
    const std::vector<int32_t>& prompt_ids,
    const std::vector<int32_t>& generated)
{
    std::vector<GlimmerLogprobStep> lp_steps;
    if (!generated.empty()) {
        std::vector<int32_t> full_seq;
        full_seq.reserve(prompt_ids.size() + generated.size() - 1u);
        full_seq.insert(full_seq.end(), prompt_ids.begin(), prompt_ids.end());
        for (size_t i = 0u; i + 1u < generated.size(); ++i) {
            full_seq.push_back(generated[i]);
        }
        std::vector<uint32_t> lp_eval_pos(generated.size());
        const uint32_t base_pos = (uint32_t)(prompt_ids.size() - 1u);
        for (size_t i = 0u; i < generated.size(); ++i) {
            lp_eval_pos[i] = base_pos + (uint32_t)i;
        }
        std::vector<float> lp_logits((size_t)generated.size() * cfg->vocab_size, 0.0f);
        glimmer_engine_set_debug_layers(eng, false);
        if (!glimmer_engine_eval_logits(eng,
                                        full_seq.data(),
                                        (uint32_t)full_seq.size(),
                                        lp_eval_pos.data(),
                                        (uint32_t)lp_eval_pos.size(),
                                        lp_logits.data(),
                                        nullptr,
                                        false)) {
            std::fprintf(stderr, "Failed to evaluate per-step logits for --dump-logprobs\n");
            return false;
        }
        lp_steps.reserve(generated.size());
        for (size_t s = 0u; s < generated.size(); ++s) {
            const float* row = lp_logits.data() + s * (size_t)cfg->vocab_size;
            lp_steps.push_back(glimmer_compute_step_logprobs(
                (uint32_t)s, row, cfg->vocab_size, generated[s], logprobs_top_k));
        }
    }
    std::string gen_text;
    if (tok_loaded) {
        gen_text = tok.decode(generated, /*skip_special=*/false);
    }
    if (!glimmer_write_logprobs_json(dump_logprobs_path.c_str(),
                                     "glimmer",
                                     logprobs_top_k,
                                     prompt_ids,
                                     generated,
                                     gen_text,
                                     lp_steps)) {
        std::fprintf(stderr, "Failed to write --dump-logprobs JSON to %s\n", dump_logprobs_path.c_str());
        return false;
    }
    return true;
}

std::string format_batch_summary_json(
    GlimmerEngine* eng,
    double load_s,
    double warmup_ms,
    double gpu_gb,
    double cuda_free_gb,
    double cuda_total_gb,
    double uma_avail_gb,
    double uma_total_gb,
    const std::vector<sparkles::BatchCaseResult>& core_results,
    const std::vector<GlimmerBatchCaseTelemetry>& telemetry)
{
    std::ostringstream jf;
    jf << "{\n"
       << "  \"arch\": \"glimmer\",\n"
       << "  \"mode\": \"batch_cases\",\n"
       << "  \"weight_format\": \"" << glimmer_weight_format_name(glimmer_engine_weight_format(eng)) << "\",\n"
       << "  \"kv_format\": \"" << (glimmer_engine_is_kv_nvfp4(eng) ? "nvfp4_hybrid" : "bf16") << "\",\n"
       << "  \"tma_prefill\": " << (glimmer_engine_use_tma_prefill(eng) ? "true" : "false") << ",\n"
       << "  \"lm_head_q2\": " << (glimmer_engine_use_lm_head_q2(eng) ? "true" : "false") << ",\n"
       << "  \"q2_fallbacks\": " << glimmer_engine_q2_fallback_count(eng) << ",\n"
       << "  \"dflash2\": " << (glimmer_engine_has_dflash2(eng) ? "true" : "false") << ",\n"
       << "  \"dflash2_nvfp4\": " << (glimmer_engine_has_dflash2_nvfp4(eng) ? "true" : "false") << ",\n"
       << "  \"dflash2_draft_len\": " << glimmer_engine_dflash2_draft_len(eng) << ",\n"
       << "  \"suffix_spec\": " << (glimmer_engine_use_suffix(eng) ? "true" : "false") << ",\n"
       << "  \"suffix_hits\": " << glimmer_engine_suffix_hits(eng) << ",\n"
       << "  \"suffix_accepted\": " << glimmer_engine_suffix_accepted(eng) << ",\n"
       << "  \"warmup_ms\": " << safe_json_num(warmup_ms) << ",\n"
       << "  \"lazy_graph_captures\": " << glimmer_engine_lazy_graph_captures(eng) << ",\n"
       << "  \"load_s\": " << safe_json_num(load_s) << ",\n"
       << "  \"gpu_gb\": " << safe_json_num(gpu_gb) << ",\n"
       << "  \"cuda_mem_free_gb\": " << safe_json_num(cuda_free_gb) << ",\n"
       << "  \"cuda_mem_total_gb\": " << safe_json_num(cuda_total_gb) << ",\n"
       << "  \"uma_mem_available_gb\": " << safe_json_num(uma_avail_gb) << ",\n"
       << "  \"uma_mem_total_gb\": " << safe_json_num(uma_total_gb) << ",\n"
       << "  \"vmm_active\": " << (glimmer_engine_vmm_active(eng) ? "true" : "false") << ",\n"
       << "  \"vmm_reserved_mb\": " << safe_json_num((double)glimmer_engine_vmm_reserved_bytes(eng) / (1024.0 * 1024.0)) << ",\n"
       << "  \"vmm_mapped_mb\": " << safe_json_num((double)glimmer_engine_vmm_mapped_bytes(eng) / (1024.0 * 1024.0)) << ",\n"
       << "  \"num_cases\": " << core_results.size() << ",\n"
       << "  \"cases\": [\n";
    for (size_t i = 0u; i < core_results.size(); ++i) {
        const sparkles::BatchCaseResult& r = core_results[i];
        const GlimmerBatchCaseTelemetry& t = telemetry[i];
        jf << "    {\n"
           << "      \"name\": \"" << glimmer_json_escape_str(r.name) << "\",\n"
           << "      \"prompt_tokens\": " << r.prompt_tokens << ",\n"
           << "      \"gen_tokens\": " << r.gen_tokens << ",\n"
           << "      \"generated_tokens\": " << r.gen_tokens << ",\n"
           << "      \"decode_tokens\": " << t.decode_tokens << ",\n"
           << "      \"prefill_ms\": " << safe_json_num(r.prefill_ms) << ",\n"
           << "      \"prefill_tok_s\": " << safe_json_num(r.prefill_tok_s) << ",\n"
           << "      \"decode_ms\": " << safe_json_num(r.decode_ms) << ",\n"
           << "      \"decode_tok_s\": " << safe_json_num(r.decode_tok_s) << ",\n"
           << "      \"wall_ms\": " << safe_json_num(r.wall_ms) << ",\n"
           << "      \"dflash2_used\": " << (t.dflash2_used ? "true" : "false") << ",\n"
           << "      \"dflash2_rounds\": " << t.dflash2_rounds << ",\n"
           << "      \"dflash2_drafted\": " << t.dflash2_drafted << ",\n"
           << "      \"dflash2_accepted\": " << t.dflash2_accepted << ",\n"
           << "      \"dflash2_avg_accepted\": " << safe_json_num(t.dflash2_avg_accepted) << ",\n"
           << "      \"dflash2_draft_ms\": " << safe_json_num(t.dflash2_draft_ms) << ",\n"
           << "      \"dflash2_verify_ms\": " << safe_json_num(t.dflash2_verify_ms) << ",\n"
           << "      \"suffix_hits\": " << t.suffix_hits << ",\n"
           << "      \"suffix_accepted\": " << t.suffix_accepted << ",\n"
           << "      \"prefill_only\": " << (t.prefill_only ? "true" : "false") << ",\n"
           << "      \"q2_fallbacks\": " << t.q2_fallbacks << "\n"
           << "    }" << ((i + 1u < core_results.size()) ? "," : "") << "\n";
    }
    jf << "  ]\n"
       << "}\n";
    return jf.str();
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    std::string model_dir;
    std::string tok_path;
    std::string prompt = "Hello, Muse-Glimmer!";
    std::string ids_str;
    std::string ids_file;
    std::string eval_pos_csv;
    std::string dump_logits_path;
    std::string dump_logprobs_path;
    std::string dump_tokens_path;
    std::string bench_json_path;
    std::string batch_cases_path;
    bool raw_prompt       = false;
    bool dump_layer_debug = false;
    uint32_t max_tokens     = 64u;
    uint32_t logprobs_top_k = 20u;

    GlimmerRuntimeOptions opts{};
    opts.max_batch     = 1u;
    opts.max_ctx       = 8192u;
    opts.prefill_chunk = 512u;

    GlimmerSamplingParams sp{};
    sp.temperature      = 0.0f;
    sp.min_p            = 0.0f;
    sp.top_p            = 1.0f;
    sp.top_k            = 0u;
    sp.presence_penalty = 0.0f;
    sp.seed             = 42ull;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need_arg = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value after %s\n", a.c_str());
                return false;
            }
            dst = argv[++i];
            return true;
        };
        std::string val;
        if (a == "--model" || a == "-m") {
            if (!need_arg(model_dir)) return 2;
        } else if (a == "--tokenizer" || a == "-t") {
            if (!need_arg(tok_path)) return 2;
        } else if (a == "--prompt" || a == "-p") {
            if (!need_arg(prompt)) return 2;
        } else if (a == "--raw-prompt") {
            raw_prompt = true;
        } else if (a == "--token-ids") {
            if (!need_arg(ids_str)) return 2;
        } else if (a == "--token-ids-file") {
            if (!need_arg(ids_file)) return 2;
        } else if (a == "--max-tokens" || a == "-n") {
            if (!need_arg(val)) return 2;
            max_tokens = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--max-ctx") {
            if (!need_arg(val)) return 2;
            opts.max_ctx = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--prefill-chunk") {
            if (!need_arg(val)) return 2;
            opts.prefill_chunk = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
            if (opts.prefill_chunk == 0u) opts.prefill_chunk = 1u;
        } else if (a == "--greedy") {
            sp.temperature = 0.0f;
            sp.min_p       = 0.0f;
            sp.top_p       = 1.0f;
            sp.top_k       = 0u;
        } else if (a == "--temperature" || a == "--temp") {
            if (!need_arg(val)) return 2;
            sp.temperature = std::strtof(val.c_str(), nullptr);
        } else if (a == "--min-p") {
            if (!need_arg(val)) return 2;
            sp.min_p = std::strtof(val.c_str(), nullptr);
        } else if (a == "--top-p") {
            if (!need_arg(val)) return 2;
            sp.top_p = std::strtof(val.c_str(), nullptr);
        } else if (a == "--top-k") {
            if (!need_arg(val)) return 2;
            sp.top_k = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        } else if (a == "--presence-penalty") {
            if (!need_arg(val)) return 2;
            sp.presence_penalty = std::strtof(val.c_str(), nullptr);
        } else if (a == "--seed") {
            if (!need_arg(val)) return 2;
            sp.seed = std::strtoull(val.c_str(), nullptr, 10);
        } else if (a == "--no-vision") {
            opts.enable_vision = false;
        } else if (a == "--no-cuda-graph") {
            opts.use_cuda_graph = false;
        } else if (a == "--no-tma-prefill") {
            opts.use_tma_prefill = false;
        } else if (a == "--no-lm-head-q2") {
            opts.use_lm_head_q2 = false;
        } else if (a == "--kv-nvfp4") {
            opts.kv_nvfp4 = true;
        } else if (a == "--dflash2-dir" || a == "--draft-model") {
            if (!need_arg(opts.dflash2_dir)) return 2;
            opts.enable_dflash2 = true;
        } else if (a == "--no-dflash2") {
            opts.enable_dflash2 = false;
            opts.dflash2_dir.clear();
        } else if (a == "--no-suffix") {
            opts.use_suffix = false;
        } else if (a == "--dflash2-draft-len") {
            if (!need_arg(val)) return 2;
            char* end = nullptr;
            const unsigned long k = std::strtoul(val.c_str(), &end, 10);
            if (!end || *end != '\0' || k > 15ul) {
                std::fprintf(stderr, "Invalid --dflash2-draft-len: %s (expected 0..15)\n", val.c_str());
                return 2;
            }
            opts.dflash2_draft_len = (uint32_t)k;
        } else if (a == "--dump-tokens") {
            if (!need_arg(dump_tokens_path)) return 2;
        } else if (a == "--dump-logprobs") {
            if (!need_arg(dump_logprobs_path)) return 2;
        } else if (a == "--logprobs-top-k") {
            if (!need_arg(val)) return 2;
            unsigned long v = std::strtoul(val.c_str(), nullptr, 10);
            if (v < 1ul)  v = 1ul;
            if (v > 64ul) v = 64ul;
            logprobs_top_k = (uint32_t)v;
        } else if (a == "--eval-positions") {
            if (!need_arg(eval_pos_csv)) return 2;
        } else if (a == "--dump-logits") {
            if (!need_arg(dump_logits_path)) return 2;
        } else if (a == "--debug-layers") {
            dump_layer_debug = true;
        } else if (a == "--bench-json") {
            if (!need_arg(bench_json_path)) return 2;
        } else if (a == "--batch-cases") {
            if (!need_arg(batch_cases_path)) return 2;
        } else if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (model_dir.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (!dump_logprobs_path.empty() || !dump_logits_path.empty() || !eval_pos_csv.empty()) {
        opts.use_lm_head_q2 = false;
    }

    GlimmerModelConfig pre_cfg{};
    std::string cfg_err;
    if (!glimmer_load_config_json(model_dir, pre_cfg, cfg_err)) {
        std::fprintf(stderr, "Failed to parse config.json from %s: %s\n", model_dir.c_str(), cfg_err.c_str());
        return 1;
    }

    const bool token_id_mode = (!ids_file.empty() || !ids_str.empty());
    sparkles::GlimmerTokenizer tok;
    const std::string tok_src = tok_path.empty() ? model_dir : tok_path;
    const bool tok_loaded = tok.load(tok_src);

    if (!batch_cases_path.empty()) {
        sparkles::BatchCasesManifest batch_manifest{};
        std::string batch_err;
        if (!sparkles::load_batch_cases_manifest(batch_cases_path, batch_manifest, &batch_err)) {
            std::fprintf(stderr, "Failed to parse --batch-cases: %s\n", batch_err.c_str());
            return 2;
        }
        std::vector<GlimmerBatchCaseExtras> batch_extras;
        if (!load_glimmer_batch_case_extras(batch_cases_path, batch_manifest.cases.size(), batch_extras, batch_err)) {
            std::fprintf(stderr, "Failed to parse --batch-cases extras: %s\n", batch_err.c_str());
            return 2;
        }

        size_t max_needed_ctx = (size_t)opts.max_ctx;
        bool all_need_no_q2   = true;
        bool all_no_dflash2   = true;
        for (size_t i = 0u; i < batch_manifest.cases.size(); ++i) {
            sparkles::BatchCaseSpec& c = batch_manifest.cases[i];
            const GlimmerBatchCaseExtras& ex = batch_extras[i];
            if (!c.has_token_ids) {
                if (!tok_loaded) {
                    std::fprintf(stderr,
                                 "Failed to load Muse-Glimmer tokenizer from %s (needed by case '%s')\n",
                                 tok_src.c_str(), c.name.c_str());
                    return 1;
                }
                const bool case_raw = c.has_raw_prompt ? c.raw_prompt : raw_prompt;
                c.token_ids = tokenize_prompt_text(tok, pre_cfg, c.prompt, case_raw);
                c.has_token_ids = true;
            }
            if (c.token_ids.empty()) {
                std::fprintf(stderr, "Batch case '%s' produced zero prompt tokens\n", c.name.c_str());
                return 2;
            }
            const uint32_t case_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            const size_t need_ctx   = c.token_ids.size() + (size_t)case_max_tok + 64u;
            if (need_ctx > max_needed_ctx) max_needed_ctx = need_ctx;
            const bool case_needs_no_q2 = ex.no_lm_head_q2 || !c.dump_logprobs.empty() ||
                                          !ex.dump_logits.empty() || !ex.eval_positions.empty();
            if (!case_needs_no_q2) all_need_no_q2 = false;
            if (!(c.has_no_dflash && c.no_dflash)) all_no_dflash2 = false;
        }
        if (max_needed_ctx > (size_t)opts.max_ctx) {
            opts.max_ctx = (uint32_t)max_needed_ctx;
        }
        /* Q2 lm_head policy for --batch-cases:
         * - If EVERY case disables Q2 (no_lm_head_q2 or dump_logprobs/dump_logits/eval_positions),
         *   disable opts.use_lm_head_q2 before glimmer_engine_create so Q2 tables are not built.
         * - If a batch mixes Q2-enabled and Q2-disabled cases, keep Q2 enabled at creation and
         *   bypass Q2 per case in decode via presence_reset (when presence_penalty==0 && temp==0,
         *   which forces glimmer_engine_decode_slots onto the exact full lm_head + d_logits path
         *   without altering sampling math). */
        if (all_need_no_q2) {
            opts.use_lm_head_q2 = false;
        }
        if (all_no_dflash2) {
            opts.enable_dflash2 = false;
            opts.dflash2_dir.clear();
        }

        double load_s = 0.0;
        GlimmerEngineGuard guard{};
        guard.eng = glimmer_engine_create(model_dir.c_str(), &opts, &load_s);
        if (!guard.eng) {
            std::fprintf(stderr, "Failed to create GlimmerEngine from %s\n", model_dir.c_str());
            return 1;
        }
        GlimmerEngine* eng = guard.eng;

        double df2_load_s = 0.0;
        if (!glimmer_engine_load_dflash2(eng, model_dir.c_str(), &df2_load_s)) {
            std::fprintf(stderr, "Failed to load DFlash-2 assistant for %s\n", model_dir.c_str());
            return 1;
        }
        load_s += df2_load_s;
        const GlimmerModelConfig* cfg = glimmer_engine_config(eng);

        auto is_eos = [&](int32_t id) -> bool {
            if (cfg) {
                for (int32_t e : cfg->eos_token_ids) {
                    if (id == e) return true;
                }
            }
            if (tok_loaded && id == tok.eos_id()) return true;
            return false;
        };

        double warmup_ms = 0.0;
        if (!glimmer_engine_warmup_serving_graphs(eng, &warmup_ms)) {
            std::fprintf(stderr, "[glimmer_engine] warning: serving graph warmup failed; using eager fallback\n");
        }

        std::fprintf(stderr,
                     "[glimmer_engine] loaded Muse-Glimmer for batch (%zu cases) "
                     "(fmt=%s, kv=%s, tma=%s, q2=%s, dflash2=%s(K=%u), suffix=%s, graph=%s [%.1fms], "
                     "H=%u, I=%u, L=%u [swa=%u full=%u], Hq=%u, Hkv=%u, D=%u, V=%u, W=%u) "
                     "in %.2fs (%.2f GiB GPU)\n",
                     batch_manifest.cases.size(),
                     glimmer_weight_format_name(glimmer_engine_weight_format(eng)),
                     glimmer_engine_is_kv_nvfp4(eng) ? "nvfp4_hybrid" : "bf16",
                     glimmer_engine_use_tma_prefill(eng) ? "on" : "off",
                     glimmer_engine_use_lm_head_q2(eng) ? "on" : "off",
                     glimmer_engine_has_dflash2(eng) ? "on" : "off",
                     glimmer_engine_dflash2_draft_len(eng),
                     glimmer_engine_use_suffix(eng) ? "on" : "off",
                     opts.use_cuda_graph ? "on" : "off", warmup_ms,
                     cfg->hidden_size, cfg->intermediate_size, cfg->num_hidden_layers,
                     cfg->num_swa_layers(), cfg->num_full_attn_layers(),
                     cfg->num_attention_heads, cfg->num_key_value_heads, cfg->head_dim,
                     cfg->vocab_size, cfg->sliding_window,
                     load_s, glimmer_engine_gpu_allocated_gb(eng));

        const bool base_use_suffix = glimmer_engine_use_suffix(eng);
        std::vector<sparkles::BatchCaseResult> core_results;
        std::vector<GlimmerBatchCaseTelemetry> tel_results;
        core_results.reserve(batch_manifest.cases.size());
        tel_results.reserve(batch_manifest.cases.size());

        for (size_t ci = 0u; ci < batch_manifest.cases.size(); ++ci) {
            const sparkles::BatchCaseSpec& c = batch_manifest.cases[ci];
            const GlimmerBatchCaseExtras& ex = batch_extras[ci];

            const uint32_t case_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            const uint32_t case_lp_k    = c.has_logprobs_top_k ? c.logprobs_top_k : logprobs_top_k;
            const bool     case_no_df2  = c.has_no_dflash && c.no_dflash;
            const bool     case_use_suf = base_use_suffix && !(c.has_no_suffix && c.no_suffix);
            const bool     case_no_q2   = ex.no_lm_head_q2 || !c.dump_logprobs.empty() ||
                                          !ex.dump_logits.empty() || !ex.eval_positions.empty();

            GlimmerSamplingParams case_sp = sp;
            if (c.has_greedy && c.greedy) {
                case_sp.temperature = 0.0f;
                case_sp.min_p       = 0.0f;
                case_sp.top_p       = 1.0f;
                case_sp.top_k       = 0u;
            }
            if (c.has_temp) {
                case_sp.temperature = (c.has_greedy && c.greedy) ? 0.0f : c.temp;
            }
            if (c.has_top_p)            case_sp.top_p            = c.top_p;
            if (c.has_top_k)            case_sp.top_k            = c.top_k;
            if (c.has_min_p)            case_sp.min_p            = c.min_p;
            if (c.has_presence_penalty) case_sp.presence_penalty = c.presence_penalty;
            if (c.has_seed)             case_sp.seed             = c.seed;

            glimmer_engine_set_use_suffix(eng, case_use_suf);
            auto restore_runtime = [&]() {
                glimmer_engine_set_use_suffix(eng, base_use_suffix);
            };

            /* 100% clean full state reset: Full KV pos, SWA ring pos, seen-mask, SuffixIndex, and DFlash-2 ring */
            glimmer_engine_reset_session(eng, 0u);
            if (glimmer_engine_has_dflash2(eng)) {
                glimmer_engine_dflash2_reset_session(eng, 0u);
            }
            glimmer_engine_sync_stream(eng);

            const auto t_wall0 = std::chrono::steady_clock::now();
            const uint64_t q2_fb_before = glimmer_engine_q2_fallback_count(eng);
            int32_t next_tok = 0;

            const auto tp0 = std::chrono::steady_clock::now();
            if (!ex.eval_positions.empty() && !ex.dump_logits.empty()) {
                std::vector<float> logits((size_t)ex.eval_positions.size() * cfg->vocab_size, 0.0f);
                if (!glimmer_engine_eval_logits(eng,
                                                c.token_ids.data(),
                                                (uint32_t)c.token_ids.size(),
                                                ex.eval_positions.data(),
                                                (uint32_t)ex.eval_positions.size(),
                                                logits.data(),
                                                &next_tok,
                                                dump_layer_debug)) {
                    restore_runtime();
                    std::fprintf(stderr, "glimmer_engine_eval_logits failed in batch case '%s'\n", c.name.c_str());
                    return 1;
                }
                std::ofstream ofs(ex.dump_logits, std::ios::binary);
                if (!ofs) {
                    restore_runtime();
                    std::fprintf(stderr, "Failed to open dump_logits file %s (case '%s')\n",
                                 ex.dump_logits.c_str(), c.name.c_str());
                    return 1;
                }
                ofs.write(reinterpret_cast<const char*>(logits.data()),
                          (std::streamsize)(logits.size() * sizeof(float)));
                ofs.close();
                if (!ofs) {
                    restore_runtime();
                    std::fprintf(stderr, "Failed writing dump_logits file %s (case '%s')\n",
                                 ex.dump_logits.c_str(), c.name.c_str());
                    return 1;
                }
            } else {
                glimmer_engine_set_debug_layers(eng, dump_layer_debug);
                GlimmerSamplingParams prefill_sp = case_sp;
                prefill_sp.presence_reset = true;
                prefill_sp.counter        = 0ull;

                const uint32_t chunk_cap = std::max(1u, glimmer_engine_prefill_chunk_cap(eng));
                size_t offset = 0u;
                while (offset < c.token_ids.size()) {
                    const uint32_t chunk = (uint32_t)std::min((size_t)chunk_cap, c.token_ids.size() - offset);
                    const bool is_last   = (offset + (size_t)chunk == c.token_ids.size());
                    if (!glimmer_engine_prefill_chunk(eng, 0u, c.token_ids.data() + offset, chunk,
                                                      is_last, &prefill_sp, is_last ? &next_tok : nullptr)) {
                        std::fprintf(stderr, "Prefill failed at offset %zu in batch case '%s'\n",
                                     offset, c.name.c_str());
                        glimmer_engine_set_debug_layers(eng, false);
                        restore_runtime();
                        return 1;
                    }
                    offset += (size_t)chunk;
                }
                glimmer_engine_set_debug_layers(eng, false);
                glimmer_engine_sync_stream(eng);

                if (!ex.dump_logits.empty()) {
                    std::vector<float> logits(cfg->vocab_size, 0.0f);
                    if (!glimmer_engine_get_logits_fp32(eng, 0u, logits.data())) {
                        restore_runtime();
                        std::fprintf(stderr, "Failed to read first-token logits for dump_logits (case '%s')\n",
                                     c.name.c_str());
                        return 1;
                    }
                    FILE* fp = std::fopen(ex.dump_logits.c_str(), "wb");
                    if (!fp) {
                        restore_runtime();
                        std::fprintf(stderr, "Failed to open dump_logits file %s (case '%s')\n",
                                     ex.dump_logits.c_str(), c.name.c_str());
                        return 1;
                    }
                    const size_t written = std::fwrite(logits.data(), sizeof(float), logits.size(), fp);
                    std::fclose(fp);
                    if (written != logits.size()) {
                        restore_runtime();
                        std::fprintf(stderr, "Short write on dump_logits file %s (case '%s')\n",
                                     ex.dump_logits.c_str(), c.name.c_str());
                        return 1;
                    }
                }
            }
            const double prefill_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
            const double prefill_s  = prefill_ms * 1e-3;

            std::vector<int32_t> generated;
            uint32_t decode_steps  = 0u;
            uint64_t df2_rounds    = 0ull;
            uint64_t df2_drafted   = 0ull;
            uint64_t df2_accepted  = 0ull;
            uint64_t suf_hits      = 0ull;
            uint64_t suf_accepted  = 0ull;
            double   df2_draft_ms  = 0.0;
            double   df2_verify_ms = 0.0;
            double   decode_ms     = 0.0;
            bool     use_dflash2_gen = false;

            if (!c.prefill_only && case_max_tok > 0u) {
                generated.push_back(next_tok);

                GlimmerSamplingParams dec_sp = case_sp;
                dec_sp.presence_reset = false;
                dec_sp.counter        = 1ull;
                if (case_no_q2 &&
                    glimmer_engine_use_lm_head_q2(eng) &&
                    dec_sp.presence_penalty == 0.0f &&
                    dec_sp.temperature == 0.0f) {
                    dec_sp.presence_reset = true;
                }

                use_dflash2_gen =
                    glimmer_engine_has_dflash2(eng) &&
                    !case_no_df2 &&
                    c.dump_logprobs.empty() &&
                    ex.eval_positions.empty() &&
                    ex.dump_logits.empty();

                auto should_stop_eos = [&](int32_t id) -> bool {
                    return !ex.ignore_eos && is_eos(id);
                };

                const auto td0 = std::chrono::steady_clock::now();
                if (use_dflash2_gen) {
                    std::vector<int32_t> emitted;
                    emitted.reserve(16u);
                    while (generated.size() < case_max_tok && !should_stop_eos(next_tok)) {
                        const uint32_t rem = case_max_tok - (uint32_t)generated.size();
                        const uint32_t step_max_emit =
                            (ex.dflash2_draft_len > 0u) ? std::min(rem, ex.dflash2_draft_len + 1u) : rem;
                        uint64_t r_drafted = 0ull, r_accepted = 0ull;
                        GlimmerSpecTiming timing{};
                        if (!glimmer_engine_spec_step_slot0(eng, next_tok, step_max_emit, /*allow_block_spec=*/true,
                                                            emitted, &r_drafted, &r_accepted, &dec_sp,
                                                            /*ignore_eos=*/ex.ignore_eos, &timing)) {
                            restore_runtime();
                            std::fprintf(stderr, "DFlash-2 speculative step failed at step %u in batch case '%s'\n",
                                         decode_steps, c.name.c_str());
                            return 1;
                        }
                        if (emitted.empty()) break;
                        if (r_drafted > 0ull) {
                            df2_rounds    += 1ull;
                            df2_drafted   += r_drafted;
                            df2_accepted  += r_accepted;
                            df2_draft_ms  += timing.draft_ms;
                            df2_verify_ms += timing.verify_ms;
                            if (timing.used_suffix) {
                                suf_hits     += 1ull;
                                suf_accepted += r_accepted;
                            }
                        }
                        bool hit_eos = false;
                        for (int32_t out_tok : emitted) {
                            generated.push_back(out_tok);
                            ++decode_steps;
                            dec_sp.counter += 1ull;
                            next_tok = out_tok;
                            if (should_stop_eos(out_tok) || generated.size() >= case_max_tok) {
                                hit_eos = should_stop_eos(out_tok);
                                break;
                            }
                        }
                        if (hit_eos) break;
                    }
                } else {
                    while (generated.size() < case_max_tok && !should_stop_eos(next_tok)) {
                        const uint32_t slot0 = 0u;
                        int32_t out_tok = 0;
                        if (!glimmer_engine_decode_slots(eng, 1u, &slot0, &next_tok, &dec_sp, &out_tok)) {
                            restore_runtime();
                            std::fprintf(stderr, "Decode failed at step %u in batch case '%s'\n",
                                         decode_steps, c.name.c_str());
                            return 1;
                        }
                        generated.push_back(out_tok);
                        ++decode_steps;
                        dec_sp.counter += 1ull;
                        next_tok = out_tok;
                    }
                }
                glimmer_engine_sync_stream(eng);
                decode_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
            }

            if (!c.dump_tokens.empty()) {
                if (!write_tokens_file(c.dump_tokens, generated)) {
                    restore_runtime();
                    std::fprintf(stderr, "Failed to write dump_tokens file %s (case '%s')\n",
                                 c.dump_tokens.c_str(), c.name.c_str());
                    return 1;
                }
            }
            if (!c.dump_logprobs.empty()) {
                if (!dump_case_logprobs(eng, cfg, tok, tok_loaded, c.dump_logprobs, case_lp_k,
                                        c.token_ids, generated)) {
                    restore_runtime();
                    return 1;
                }
            }
            restore_runtime();

            const double wall_ms          = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t_wall0).count();
            const double decode_s         = decode_ms * 1e-3;
            const double prefill_tok_s    = (prefill_s > 0.0) ? ((double)c.token_ids.size() / prefill_s) : 0.0;
            const double decode_tok_s     = (decode_s > 0.0)  ? ((double)decode_steps / decode_s) : 0.0;
            const double avg_accepted_len = (df2_rounds > 0ull)
                                                ? ((double)(df2_accepted + df2_rounds) / (double)df2_rounds)
                                                : 0.0;
            const uint64_t q2_fb_after    = glimmer_engine_q2_fallback_count(eng);

            sparkles::BatchCaseResult core_res{};
            core_res.name          = c.name;
            core_res.prompt_tokens = (uint32_t)c.token_ids.size();
            core_res.gen_tokens    = (uint32_t)generated.size();
            core_res.prefill_ms    = prefill_ms;
            core_res.prefill_tok_s = prefill_tok_s;
            core_res.decode_ms     = decode_ms;
            core_res.decode_tok_s  = decode_tok_s;
            core_res.wall_ms       = wall_ms;
            core_res.tokens        = std::move(generated);

            GlimmerBatchCaseTelemetry tel{};
            tel.decode_tokens        = decode_steps;
            tel.dflash2_used         = use_dflash2_gen;
            tel.dflash2_rounds       = df2_rounds;
            tel.dflash2_drafted      = df2_drafted;
            tel.dflash2_accepted     = df2_accepted;
            tel.dflash2_avg_accepted = avg_accepted_len;
            tel.dflash2_draft_ms     = df2_draft_ms;
            tel.dflash2_verify_ms    = df2_verify_ms;
            tel.suffix_hits          = suf_hits;
            tel.suffix_accepted      = suf_accepted;
            tel.prefill_only         = c.prefill_only;
            tel.q2_fallbacks         = (q2_fb_after >= q2_fb_before) ? (q2_fb_after - q2_fb_before) : 0ull;

            if (use_dflash2_gen && df2_rounds > 0ull) {
                std::fprintf(stderr,
                             "[glimmer_engine] batch[%zu/%zu] %s: prefill %u tok (%.1f tok/s) | "
                             "decode %u tok (%.1f tok/s) | dflash2 rounds=%llu avg_acc=%.3f suffix_hits=%llu\n",
                             ci + 1u, batch_manifest.cases.size(), c.name.c_str(),
                             core_res.prompt_tokens, core_res.prefill_tok_s,
                             tel.decode_tokens, core_res.decode_tok_s,
                             (unsigned long long)tel.dflash2_rounds, tel.dflash2_avg_accepted,
                             (unsigned long long)tel.suffix_hits);
            } else {
                std::fprintf(stderr,
                             "[glimmer_engine] batch[%zu/%zu] %s: prefill %u tok (%.1f tok/s) | "
                             "decode %u tok (%.1f tok/s)\n",
                             ci + 1u, batch_manifest.cases.size(), c.name.c_str(),
                             core_res.prompt_tokens, core_res.prefill_tok_s,
                             tel.decode_tokens, core_res.decode_tok_s);
            }
            core_results.push_back(std::move(core_res));
            tel_results.push_back(tel);
        }

        const double gpu_gb = glimmer_engine_gpu_allocated_gb(eng);
        size_t cuda_free_b = 0u, cuda_total_b = 0u;
        double cuda_free_gb = 0.0, cuda_total_gb = 0.0;
        if (cudaMemGetInfo(&cuda_free_b, &cuda_total_b) == cudaSuccess) {
            cuda_free_gb  = (double)cuda_free_b  / (1024.0 * 1024.0 * 1024.0);
            cuda_total_gb = (double)cuda_total_b / (1024.0 * 1024.0 * 1024.0);
        }
        double uma_total_gb = -1.0, uma_avail_gb = -1.0;
        read_uma_meminfo_gb(uma_total_gb, uma_avail_gb);

        /* Write shared core/batch_cases.h summary JSON when summary_out is requested */
        if (!batch_manifest.summary_out.empty()) {
            if (!sparkles::write_batch_cases_summary_json(batch_manifest.summary_out, "glimmer", load_s, core_results)) {
                std::fprintf(stderr, "Failed writing batch-cases summary JSON to %s\n",
                             batch_manifest.summary_out.c_str());
                return 1;
            }
        }

        const std::string telemetry_json = format_batch_summary_json(
            eng, load_s, warmup_ms, gpu_gb, cuda_free_gb, cuda_total_gb, uma_avail_gb, uma_total_gb,
            core_results, tel_results);

        if (!bench_json_path.empty() && bench_json_path != batch_manifest.summary_out) {
            std::ofstream jf(bench_json_path);
            if (!jf) {
                std::fprintf(stderr, "Failed to open --bench-json file %s\n", bench_json_path.c_str());
                return 1;
            }
            jf << telemetry_json;
            jf.close();
            if (!jf) {
                std::fprintf(stderr, "Failed writing --bench-json file %s\n", bench_json_path.c_str());
                return 1;
            }
        }
        std::fwrite(telemetry_json.data(), 1u, telemetry_json.size(), stdout);
        std::fflush(stdout);
        return 0;
    }

    std::vector<int32_t> prompt_ids;
    if (!ids_file.empty()) {
        prompt_ids = read_ids_file(ids_file);
        if (prompt_ids.empty()) {
            std::fprintf(stderr, "Empty or invalid --token-ids-file: %s\n", ids_file.c_str());
            return 2;
        }
    } else if (!ids_str.empty()) {
        if (!parse_ids_str(ids_str, prompt_ids) || prompt_ids.empty()) {
            std::fprintf(stderr, "Failed to parse --token-ids: %s\n", ids_str.c_str());
            return 2;
        }
    } else {
        if (!tok_loaded) {
            std::fprintf(stderr, "Failed to load Muse-Glimmer tokenizer from %s\n", tok_src.c_str());
            return 1;
        }
        prompt_ids = tokenize_prompt_text(tok, pre_cfg, prompt, raw_prompt);
    }

    if (prompt_ids.empty()) {
        std::fprintf(stderr, "Prompt produced zero tokens\n");
        return 2;
    }

    const size_t min_ctx = prompt_ids.size() + (size_t)max_tokens + 64u;
    if (min_ctx > (size_t)opts.max_ctx) {
        opts.max_ctx = (uint32_t)min_ctx;
    }

    double load_s = 0.0;
    GlimmerEngine* eng = glimmer_engine_create(model_dir.c_str(), &opts, &load_s);
    if (!eng) {
        std::fprintf(stderr, "Failed to create GlimmerEngine from %s\n", model_dir.c_str());
        return 1;
    }
    double df2_load_s = 0.0;
    if (!glimmer_engine_load_dflash2(eng, model_dir.c_str(), &df2_load_s)) {
        std::fprintf(stderr, "Failed to load DFlash-2 assistant for %s\n", model_dir.c_str());
        glimmer_engine_unload_dflash2(eng);
        glimmer_engine_free(eng);
        return 1;
    }
    load_s += df2_load_s;
    const GlimmerModelConfig* cfg = glimmer_engine_config(eng);

    auto is_eos = [&](int32_t id) -> bool {
        if (cfg) {
            for (int32_t e : cfg->eos_token_ids) {
                if (id == e) return true;
            }
        }
        if (tok_loaded && id == tok.eos_id()) return true;
        return false;
    };

    double warmup_ms = 0.0;
    if (!glimmer_engine_warmup_serving_graphs(eng, &warmup_ms)) {
        std::fprintf(stderr, "[glimmer_engine] warning: serving graph warmup failed; using eager fallback\n");
    }

    std::fprintf(stderr,
                 "[glimmer_engine] loaded Muse-Glimmer (fmt=%s, kv=%s, tma=%s, q2=%s, dflash2=%s(K=%u), suffix=%s, graph=%s [%.1fms], "
                 "H=%u, I=%u, L=%u [swa=%u full=%u], Hq=%u, Hkv=%u, D=%u, V=%u, W=%u) in %.2fs (%.2f GiB GPU)\n",
                 glimmer_weight_format_name(glimmer_engine_weight_format(eng)),
                 glimmer_engine_is_kv_nvfp4(eng) ? "nvfp4_hybrid" : "bf16",
                 glimmer_engine_use_tma_prefill(eng) ? "on" : "off",
                 glimmer_engine_use_lm_head_q2(eng) ? "on" : "off",
                 glimmer_engine_has_dflash2(eng) ? "on" : "off",
                 glimmer_engine_dflash2_draft_len(eng),
                 glimmer_engine_use_suffix(eng) ? "on" : "off",
                 opts.use_cuda_graph ? "on" : "off", warmup_ms,
                 cfg->hidden_size, cfg->intermediate_size, cfg->num_hidden_layers,
                 cfg->num_swa_layers(), cfg->num_full_attn_layers(),
                 cfg->num_attention_heads, cfg->num_key_value_heads, cfg->head_dim,
                 cfg->vocab_size, cfg->sliding_window,
                 load_s, glimmer_engine_gpu_allocated_gb(eng));

    const std::vector<uint32_t> eval_pos = parse_csv_u32(eval_pos_csv);
    int32_t next_tok = 0;

    const auto tp0 = std::chrono::steady_clock::now();
    if (!eval_pos.empty() && !dump_logits_path.empty()) {
        std::vector<float> logits((size_t)eval_pos.size() * cfg->vocab_size, 0.0f);
        if (!glimmer_engine_eval_logits(eng,
                                        prompt_ids.data(),
                                        (uint32_t)prompt_ids.size(),
                                        eval_pos.data(),
                                        (uint32_t)eval_pos.size(),
                                        logits.data(),
                                        &next_tok,
                                        dump_layer_debug)) {
            std::fprintf(stderr, "glimmer_engine_eval_logits failed\n");
            glimmer_engine_free(eng);
            return 1;
        }
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open --dump-logits file %s\n", dump_logits_path.c_str());
            glimmer_engine_free(eng);
            return 1;
        }
        ofs.write(reinterpret_cast<const char*>(logits.data()),
                  (std::streamsize)(logits.size() * sizeof(float)));
        ofs.close();
    } else {
        glimmer_engine_set_debug_layers(eng, dump_layer_debug);
        GlimmerSamplingParams prefill_sp = sp;
        prefill_sp.presence_reset = true;
        prefill_sp.counter        = 0ull;

        const uint32_t chunk_cap = std::max(1u, glimmer_engine_prefill_chunk_cap(eng));
        size_t offset = 0u;
        while (offset < prompt_ids.size()) {
            const uint32_t chunk = (uint32_t)std::min((size_t)chunk_cap, prompt_ids.size() - offset);
            const bool is_last   = (offset + (size_t)chunk == prompt_ids.size());
            if (!glimmer_engine_prefill_chunk(eng, 0u, prompt_ids.data() + offset, chunk,
                                              is_last, &prefill_sp, is_last ? &next_tok : nullptr)) {
                std::fprintf(stderr, "Prefill failed at offset %zu\n", offset);
                glimmer_engine_set_debug_layers(eng, false);
                glimmer_engine_free(eng);
                return 1;
            }
            offset += (size_t)chunk;
        }
        glimmer_engine_set_debug_layers(eng, false);

        if (!dump_logits_path.empty()) {
            std::vector<float> logits(cfg->vocab_size, 0.0f);
            if (!glimmer_engine_get_logits_fp32(eng, 0u, logits.data())) {
                std::fprintf(stderr, "Failed to read first-token logits for --dump-logits\n");
                glimmer_engine_free(eng);
                return 1;
            }
            FILE* fp = std::fopen(dump_logits_path.c_str(), "wb");
            if (!fp) {
                std::fprintf(stderr, "Failed to open --dump-logits file %s\n", dump_logits_path.c_str());
                glimmer_engine_free(eng);
                return 1;
            }
            std::fwrite(logits.data(), sizeof(float), logits.size(), fp);
            std::fclose(fp);
        }
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    const double prefill_s  = prefill_ms * 1e-3;

    std::vector<int32_t> generated;
    if (max_tokens > 0u) generated.push_back(next_tok);

    GlimmerSamplingParams dec_sp = sp;
    dec_sp.presence_reset = false;
    dec_sp.counter        = 1ull;

    const bool use_dflash2_gen =
        glimmer_engine_has_dflash2(eng) &&
        dump_logprobs_path.empty() &&
        eval_pos.empty() &&
        dump_logits_path.empty();

    uint64_t df2_rounds    = 0ull;
    uint64_t df2_drafted   = 0ull;
    uint64_t df2_accepted  = 0ull;
    uint64_t suf_hits      = 0ull;
    uint64_t suf_accepted  = 0ull;
    double   df2_draft_ms  = 0.0;
    double   df2_verify_ms = 0.0;

    const auto td0 = std::chrono::steady_clock::now();
    uint32_t decode_steps = 0u;
    if (use_dflash2_gen) {
        std::vector<int32_t> emitted;
        emitted.reserve(16u);
        while (generated.size() < max_tokens && !is_eos(next_tok)) {
            const uint32_t rem = max_tokens - (uint32_t)generated.size();
            uint64_t r_drafted = 0ull, r_accepted = 0ull;
            GlimmerSpecTiming timing{};
            if (!glimmer_engine_spec_step_slot0(eng, next_tok, rem, /*allow_block_spec=*/true,
                                                emitted, &r_drafted, &r_accepted, &dec_sp,
                                                /*ignore_eos=*/false, &timing)) {
                std::fprintf(stderr, "DFlash-2 speculative step failed at step %u\n", decode_steps);
                glimmer_engine_unload_dflash2(eng);
                glimmer_engine_free(eng);
                return 1;
            }
            if (emitted.empty()) break;
            if (r_drafted > 0ull) {
                df2_rounds    += 1ull;
                df2_drafted   += r_drafted;
                df2_accepted  += r_accepted;
                df2_draft_ms  += timing.draft_ms;
                df2_verify_ms += timing.verify_ms;
                if (timing.used_suffix) {
                    suf_hits     += 1ull;
                    suf_accepted += r_accepted;
                }
            }
            bool hit_eos = false;
            for (int32_t out_tok : emitted) {
                generated.push_back(out_tok);
                ++decode_steps;
                dec_sp.counter += 1ull;
                next_tok = out_tok;
                if (is_eos(out_tok) || generated.size() >= max_tokens) {
                    hit_eos = is_eos(out_tok);
                    break;
                }
            }
            if (hit_eos) break;
        }
    } else {
        while (generated.size() < max_tokens && !is_eos(next_tok)) {
            const uint32_t slot0 = 0u;
            int32_t out_tok = 0;
            if (!glimmer_engine_decode_slots(eng, 1u, &slot0, &next_tok, &dec_sp, &out_tok)) {
                std::fprintf(stderr, "Decode failed at step %u\n", decode_steps);
                glimmer_engine_unload_dflash2(eng);
                glimmer_engine_free(eng);
                return 1;
            }
            generated.push_back(out_tok);
            ++decode_steps;
            dec_sp.counter += 1ull;
            next_tok = out_tok;
        }
    }
    glimmer_engine_sync_stream(eng);
    const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double decode_s  = decode_ms * 1e-3;

    const double gpu_gb            = glimmer_engine_gpu_allocated_gb(eng);
    const double prefill_tok_s     = (prefill_s > 0.0) ? ((double)prompt_ids.size() / prefill_s) : 0.0;
    const double decode_tok_s      = (decode_s > 0.0)  ? ((double)decode_steps / decode_s) : 0.0;
    const double avg_accepted_len  = (df2_rounds > 0ull)
                                         ? ((double)(df2_accepted + df2_rounds) / (double)df2_rounds)
                                         : 0.0;
    const double effective_tok_s   = decode_tok_s;

    size_t cuda_free_b = 0u, cuda_total_b = 0u;
    double cuda_free_gb = 0.0, cuda_total_gb = 0.0;
    if (cudaMemGetInfo(&cuda_free_b, &cuda_total_b) == cudaSuccess) {
        cuda_free_gb  = (double)cuda_free_b  / (1024.0 * 1024.0 * 1024.0);
        cuda_total_gb = (double)cuda_total_b / (1024.0 * 1024.0 * 1024.0);
    }
    double uma_total_gb = -1.0, uma_avail_gb = -1.0;
    read_uma_meminfo_gb(uma_total_gb, uma_avail_gb);

    if (token_id_mode) {
        std::printf("load_s: %.4f\n", load_s);
        std::printf("gpu_gb: %.4f\n", gpu_gb);
        std::printf("prefill_tokens: %zu\n", prompt_ids.size());
        std::printf("prefill_ms: %.3f\n", prefill_ms);
        std::printf("decode_tokens: %u\n", decode_steps);
        std::printf("decode_ms: %.3f\n", decode_ms);
        if (use_dflash2_gen && df2_rounds > 0ull) {
            std::printf("rounds: %llu\n", (unsigned long long)df2_rounds);
            std::printf("avg_accepted_len: %.3f\n", avg_accepted_len);
            std::printf("effective_tok_s: %.2f\n", effective_tok_s);
            std::printf("draft_ms: %.3f\n", df2_draft_ms);
            std::printf("verify_ms: %.3f\n", df2_verify_ms);
            std::printf("suffix_hits: %llu\n", (unsigned long long)suf_hits);
            std::printf("suffix_accepted: %llu\n", (unsigned long long)suf_accepted);
        }
        std::printf("generated_token_ids:");
        for (int32_t id : generated) std::printf(" %d", id);
        std::printf("\n");
    } else {
        std::printf("%s\n", tok.decode(generated, true).c_str());
        if (use_dflash2_gen && df2_rounds > 0ull) {
            std::printf("[dflash2] rounds=%llu avg_accepted_len=%.3f effective_tok_s=%.2f draft_ms=%.3f verify_ms=%.3f suffix_hits=%llu suffix_acc=%llu\n",
                        (unsigned long long)df2_rounds, avg_accepted_len, effective_tok_s,
                        df2_draft_ms, df2_verify_ms,
                        (unsigned long long)suf_hits, (unsigned long long)suf_accepted);
        }
    }

    if (use_dflash2_gen && df2_rounds > 0ull) {
        std::fprintf(stderr,
                     "[glimmer_engine] prefill %zu tok in %.3fs (%.1f tok/s) | decode %u tok in %.3fs (%.1f tok/s) "
                     "| dflash2 rounds=%llu avg_accepted_len=%.3f effective_tok_s=%.1f draft_ms=%.2f verify_ms=%.2f suffix_hits=%llu suffix_acc=%llu\n",
                     prompt_ids.size(), prefill_s, prefill_tok_s,
                     decode_steps, decode_s, decode_tok_s,
                     (unsigned long long)df2_rounds, avg_accepted_len, effective_tok_s,
                     df2_draft_ms, df2_verify_ms,
                     (unsigned long long)suf_hits, (unsigned long long)suf_accepted);
    } else {
        std::fprintf(stderr,
                     "[glimmer_engine] prefill %zu tok in %.3fs (%.1f tok/s) | decode %u tok in %.3fs (%.1f tok/s)\n",
                     prompt_ids.size(), prefill_s, prefill_tok_s,
                     decode_steps, decode_s, decode_tok_s);
    }

    if (!dump_tokens_path.empty()) {
        if (!write_tokens_file(dump_tokens_path, generated)) {
            std::fprintf(stderr, "Failed to open --dump-tokens file %s\n", dump_tokens_path.c_str());
            glimmer_engine_unload_dflash2(eng);
            glimmer_engine_free(eng);
            return 1;
        }
    }

    if (!dump_logprobs_path.empty()) {
        if (!dump_case_logprobs(eng, cfg, tok, tok_loaded, dump_logprobs_path, logprobs_top_k,
                                prompt_ids, generated)) {
            glimmer_engine_unload_dflash2(eng);
            glimmer_engine_free(eng);
            return 1;
        }
    }

    if (!bench_json_path.empty()) {
        std::ofstream jf(bench_json_path);
        if (!jf) {
            std::fprintf(stderr, "Failed to open --bench-json file %s\n", bench_json_path.c_str());
            glimmer_engine_free(eng);
            return 1;
        }
        jf << "{\n"
           << "  \"arch\": \"glimmer\",\n"
           << "  \"weight_format\": \"" << glimmer_weight_format_name(glimmer_engine_weight_format(eng)) << "\",\n"
           << "  \"kv_format\": \"" << (glimmer_engine_is_kv_nvfp4(eng) ? "nvfp4_hybrid" : "bf16") << "\",\n"
           << "  \"tma_prefill\": " << (glimmer_engine_use_tma_prefill(eng) ? "true" : "false") << ",\n"
           << "  \"lm_head_q2\": " << (glimmer_engine_use_lm_head_q2(eng) ? "true" : "false") << ",\n"
           << "  \"q2_fallbacks\": " << glimmer_engine_q2_fallback_count(eng) << ",\n"
           << "  \"dflash2\": " << (glimmer_engine_has_dflash2(eng) ? "true" : "false") << ",\n"
           << "  \"dflash2_nvfp4\": " << (glimmer_engine_has_dflash2_nvfp4(eng) ? "true" : "false") << ",\n"
           << "  \"dflash2_draft_len\": " << glimmer_engine_dflash2_draft_len(eng) << ",\n"
           << "  \"suffix_spec\": " << (glimmer_engine_use_suffix(eng) ? "true" : "false") << ",\n"
           << "  \"suffix_hits\": " << suf_hits << ",\n"
           << "  \"suffix_accepted\": " << suf_accepted << ",\n"
           << "  \"rounds\": " << df2_rounds << ",\n"
           << "  \"drafted_tokens\": " << df2_drafted << ",\n"
           << "  \"accepted_tokens\": " << df2_accepted << ",\n"
           << "  \"avg_accepted_len\": " << avg_accepted_len << ",\n"
           << "  \"effective_tok_s\": " << effective_tok_s << ",\n"
           << "  \"draft_ms\": " << df2_draft_ms << ",\n"
           << "  \"verify_ms\": " << df2_verify_ms << ",\n"
           << "  \"warmup_ms\": " << warmup_ms << ",\n"
           << "  \"lazy_graph_captures\": " << glimmer_engine_lazy_graph_captures(eng) << ",\n"
           << "  \"load_s\": " << load_s << ",\n"
           << "  \"gpu_gb\": " << gpu_gb << ",\n"
           << "  \"cuda_mem_free_gb\": " << cuda_free_gb << ",\n"
           << "  \"cuda_mem_total_gb\": " << cuda_total_gb << ",\n"
           << "  \"uma_mem_available_gb\": " << uma_avail_gb << ",\n"
           << "  \"uma_mem_total_gb\": " << uma_total_gb << ",\n"
           << "  \"vmm_active\": " << (glimmer_engine_vmm_active(eng) ? "true" : "false") << ",\n"
           << "  \"vmm_reserved_mb\": " << ((double)glimmer_engine_vmm_reserved_bytes(eng) / (1024.0 * 1024.0)) << ",\n"
           << "  \"vmm_mapped_mb\": " << ((double)glimmer_engine_vmm_mapped_bytes(eng) / (1024.0 * 1024.0)) << ",\n"
           << "  \"prefill_tokens\": " << prompt_ids.size() << ",\n"
           << "  \"prefill_ms\": " << prefill_ms << ",\n"
           << "  \"prefill_tok_s\": " << prefill_tok_s << ",\n"
           << "  \"decode_tokens\": " << decode_steps << ",\n"
           << "  \"decode_ms\": " << decode_ms << ",\n"
           << "  \"decode_tok_s\": " << decode_tok_s << ",\n"
           << "  \"total_generated_tokens\": " << generated.size() << "\n"
           << "}\n";
        jf.close();
    }

    glimmer_engine_unload_dflash2(eng);
    glimmer_engine_free(eng);
    return 0;
}
