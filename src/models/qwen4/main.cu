/*
 * CLI frontend for the standalone Qwen/Qwen4-35B-A3B GB10 inference engine.
 */

#include "qwen4_config.h"
#include "qwen4_tokenizer.h"
#include "qwen4_bpe.h"
#include "dflash2.h"
#include "core/batch_cases.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct LogprobStepRecord {
    uint32_t step = 0u;
    int32_t  chosen_id = 0;
    double   chosen_logprob = 0.0;
    std::vector<std::pair<int32_t, double>> top_k;
};

static std::string json_escape_str(const std::string& s) {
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
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned int)c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
                break;
        }
    }
    return out;
}

static LogprobStepRecord compute_step_logprobs(
    uint32_t step,
    const float* logits,
    uint32_t vocab_size,
    int32_t chosen_id,
    uint32_t top_k)
{
    LogprobStepRecord rec;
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

static bool write_logprobs_json(
    const char* path,
    const char* arch,
    uint32_t top_k,
    const std::vector<int32_t>& prompt_tokens,
    const std::vector<int32_t>& generated_tokens,
    const std::string& generated_text,
    const std::vector<LogprobStepRecord>& steps)
{
    FILE* fp = fopen(path, "w");
    if (!fp) return false;
    fprintf(fp, "{\n");
    fprintf(fp, "  \"schema_version\": 1,\n");
    fprintf(fp, "  \"arch\": \"%s\",\n", arch);
    fprintf(fp, "  \"top_k\": %u,\n", top_k);
    fprintf(fp, "  \"prompt_token_ids\": [");
    for (size_t i = 0u; i < prompt_tokens.size(); ++i) {
        fprintf(fp, "%s%d", i ? ", " : "", prompt_tokens[i]);
    }
    fprintf(fp, "],\n");
    fprintf(fp, "  \"generated_token_ids\": [");
    for (size_t i = 0u; i < generated_tokens.size(); ++i) {
        fprintf(fp, "%s%d", i ? ", " : "", generated_tokens[i]);
    }
    fprintf(fp, "],\n");
    fprintf(fp, "  \"generated_text\": \"%s\",\n", json_escape_str(generated_text).c_str());
    fprintf(fp, "  \"steps\": [\n");
    for (size_t s = 0u; s < steps.size(); ++s) {
        const auto& st = steps[s];
        fprintf(fp, "    {\"step\": %u, \"chosen_id\": %d, \"chosen_logprob\": %.6f, \"top_k\": [",
                st.step, st.chosen_id, st.chosen_logprob);
        for (size_t j = 0u; j < st.top_k.size(); ++j) {
            fprintf(fp, "%s[%d, %.6f]", j ? ", " : "", st.top_k[j].first, st.top_k[j].second);
        }
        fprintf(fp, "]}%s\n", (s + 1u < steps.size()) ? "," : "");
    }
    fprintf(fp, "  ]\n");
    fprintf(fp, "}\n");
    const bool ok = (ferror(fp) == 0);
    fclose(fp);
    return ok;
}

static bool load_batch_prompts_file(const char* path, std::vector<std::vector<int32_t>>& out) {
    out.clear();
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string content = ss.str();

    /* JSON format (e.g. bench/prompts.json): extract token_ids arrays from standard_prompts (or whole doc) */
    size_t search_start = 0;
    size_t search_end   = content.size();
    size_t sp_pos = content.find("\"standard_prompts\"");
    if (sp_pos != std::string::npos) {
        search_start = sp_pos;
        size_t lc_pos = content.find("\"long_context_prompts\"", sp_pos);
        if (lc_pos != std::string::npos) search_end = lc_pos;
    }

    size_t p = search_start;
    while (p < search_end) {
        size_t k = content.find("\"token_ids\"", p);
        if (k == std::string::npos || k >= search_end) break;
        size_t lb = content.find('[', k);
        size_t rb = (lb != std::string::npos) ? content.find(']', lb) : std::string::npos;
        if (lb == std::string::npos || rb == std::string::npos || rb > search_end) break;
        std::vector<int32_t> ids;
        if (qwen4_parse_token_ids_str(content.substr(lb + 1, rb - lb - 1), ids) && !ids.empty()) {
            out.push_back(std::move(ids));
        }
        p = rb + 1;
    }
    if (!out.empty()) return true;

    /* Fallback: plain text file with one prompt's token IDs per non-empty line */
    std::istringstream ls(content);
    std::string line;
    while (std::getline(ls, line)) {
        std::vector<int32_t> ids;
        if (qwen4_parse_token_ids_str(line, ids) && !ids.empty()) {
            out.push_back(std::move(ids));
        }
    }
    return !out.empty();
}

static void print_usage(const char* prog) {
    fprintf(stderr,
        "Usage: %s --model <path.q4gb10> [options]\n"
        "Options:\n"
        "  --model <path>           Path to Q4GB10 v1 model file (required)\n"
        "  --tokenizer-dir <dir>    Tokenizer directory (optional, for prompt strings / logprob text)\n"
        "  --ple-dir <dir>          HF safetensors directory for external PLE shards\n"
        "  --ple-fp8-file <path>    Pre-baked PLEFP8/PLEQ4LM1 binary file (skips BF16 shards & GPU quant)\n"
        "  --ple-q4-file <path>     Opt-in 4-bit Lloyd-Max PLEQ4LM1 binary (-9.9 GiB vs FP8; or SPARKLES_PLE_Q4=1)\n"
        "  --no-ple-q4              Disable PLEQ4LM1 opt-in / fallback discovery\n"
        "  --moe-int3-file <path>   Dual-resident INT3 g128 MoE gate/up sidecar (MOEI3GU1)\n"
        "  --no-moe-int3            Disable automatic qwen4_moe_int3_gu.bin discovery\n"
        "  --moe-int3-down-file <p> Dual-resident INT3 g128 MoE down sidecar (MOEI3DN1)\n"
        "  --no-moe-int3-down       Disable automatic qwen4_moe_int3_down.bin discovery\n"
        "  --dense-rht-file <path>  Dual-resident B16-RHT + H2-GPTQ NVFP4 dense sidecar (DENSEW4R1)\n"
        "  --no-dense-rht           Disable automatic qwen4_dense_rht_nvfp4.bin discovery\n"
        "  --lm-pca32-file <path>   Opt-in PCA-32 L2 exact-certificate greedy lm_head sidecar\n"
        "  --think-topk-mode <0..2> <think> MoE Top-12 routing mode (0=off, 1=eq4_12, 2=renorm_12)\n"
        "  --dspark16-dir <dir>     Enable Q4-DSpark-16 block-16 parallel drafter from checkpoint dir\n"
        "  --ple-disk               Stream FP8 PLE rows on demand from --ple-fp8-file (-20.5 GiB UMA)\n"
        "  --save-ple-fp8 <path>    Convert BF16 PLE shards in --ple-dir once on GPU to PLEFP8 file\n"
        "  --ple-host-mapped        Map PLE table via cudaHostAllocMapped instead of cudaMalloc\n"
        "  --ple-fp8                Quantize resident PLE table on-GPU to FP8 E4M3 + FP16 row scales (-20 GiB RAM)\n"
        "  --evict-pagecache        Force POSIX_FADV_DONTNEED before/during/after load (cold-load test)\n"
        "  --verify-checksum        Verify full CRC32 checksum of every Q4GB10 tensor record on load\n"
        "  --kv-fp8                 Store QSA K/V cache in FP8 E4M3 + per-head scales (2x smaller KV cache & faster QSA)\n"
        "  --kv-nvfp4               Store QSA K/V cache in QAT-native NVFP4 (VEC16_UE4M3 + head scale, ~1.76x smaller than FP8)\n"
        "  --indexer-fp8            Store QSA indexer block-key pool in FP8 E4M3 + per-block scales (2x smaller/faster)\n"
        "  --gdn-state-bf16         Store GDN recurrent state S in BF16 (FP32 math in registers, 2x less state traffic/RAM)\n"
        "  --batch <B>              Number of concurrent sessions (1..32, default: 1)\n"
        "  --batch-prompts-file <p> JSON (bench/prompts.json) or line-separated prompts file for --batch\n"
        "  --batch-cases <json>     Load weights once and run multi-case JSON manifest sequentially with full state resets\n"
        "  --bench-reps <R>         Warm benchmark repetitions inside one model load (default: 1)\n"
        "  --token-ids <csv>        Comma/space-separated input token IDs\n"
        "  --token-ids-file <path>  File containing input token IDs\n"
        "  --max-tokens <N>         Maximum new tokens to generate (default: 64)\n"
        "  --greedy                 Greedy argmax decoding (default)\n"
        "  --temp <float>           Sampling temperature (0 = greedy)\n"
        "  --top-k <int>            Top-k sampling cutoff (0 = disabled)\n"
        "  --top-p <float>          Top-p nucleus sampling threshold (default: 1.0)\n"
        "  --min-p <float>          Min-p relative probability threshold (default: 0.0)\n"
        "  --seed <uint64>          RNG seed (default: 42)\n"
        "  --mtp <0..3>             MTP speculative draft depth (default: 0)\n"
        "  --mtp-adaptive           Dynamic per-step Batched MTP depth kd in [1..mtp] (auto-enables 64K auto-shortlist)\n"
        "  --no-mtp-adaptive        Disable adaptive Batched MTP depth selection\n"
        "  --draft-vocab <N|auto>   Limit MTP draft lm_head to first N vocab rows (0=full, auto=65536 w/ auto-escalation)\n"
        "  --draft-vocab-auto       Auto-escalate draft_vocab -> full vocab on high-ID/multilingual streams (default: ON)\n"
        "  --no-draft-vocab-auto    Force static draft_vocab without EWMA auto-escalation\n"
        "  --dflash2 <dir>          Enable DFlash2 block-8 parallel drafter from checkpoint dir\n"
        "  --dflash2-fp8            Quantize DFlash2 5-layer dense projections to FP8_ROW on GPU\n"
        "  --dflash2-nvfp4          Quantize DFlash2 5-layer qkv/o/mlp to NVFP4 + fused SM121 TC kernels\n"
        "  --dflash2-max-draft <N>  Cap DFlash2 verified draft tokens per cycle (1..7, 0=7)\n"
        "  --dflash2-adaptive       Confidence-adaptive verify width kd in [0..max_draft]\n"
        "  --dflash2-tree-cap <N>   Max total tokens in forked tree verify (0=off, 2..16, auto=16 w/ adaptive)\n"
        "  --no-dflash2-tree        Disable forked tree verification (linear chain only)\n"
        "  --dflash-full-head       Force full 248K DFlash2 draft lm_head (disables L2 shortlist+supp)\n"
        "  --dflash-shortlist <N>   Set DFlash2 static shortlist vocab size (default: 65536, 0=full 248K)\n"
        "  --dflash2-mtp-fallback   Enable low-confidence MTP-1 fallback (auto-on with --dflash2-adaptive)\n"
        "  --no-dflash2-mtp-fallback Disable automatic MTP-1 fallback with --dflash2-adaptive\n"
        "  --suffix-spec            Enable zero-VRAM SuffixIndex n-gram drafter (standalone or hybrid)\n"
        "  --suffix-min-match <N>   Minimum suffix match length (0=auto: 4 standalone, 6 hybrid)\n"
        "  --steering-vec <path>    Preload compact BF16 .svec activation steering vector (repeatable, up to 8)\n"
        "  --steering-proj <float>  Default directional projection scale (default: 0.0)\n"
        "  --steering-add <float>   Default additive steering scale (default: 0.0)\n"
        "  --steering-decode-only   Apply steering during decode/verify only (default: ON)\n"
        "  --no-steering-decode-only Also apply steering during prompt prefill\n"
        "  --no-graph               Disable CUDA Graph capture (run eager)\n"
        "  --max-ctx <N>            Maximum context length (default: 4096)\n"
        "  --prefill-chunk <N>      Prefill chunk size (default: 1024)\n"
        "  --prefill-mode <0|1|2>   Prefill GEMM mode: 0=native FP8+NVFP4, 1=FP8+W4A8, 2=BF16 (default: 1)\n"
        "  --eval-positions <csv>   Zero-based prompt positions for teacher-forced --dump-logits\n"
        "  --dump-logits <path>     Dump FP32 logits (eval-positions, or last prefill token)\n"
        "  --dump-all-logits        Also append FP32 logits for every committed decode step\n"
        "  --dump-logprobs <path>   Write per-step exact FP64 top-K logprobs JSON\n"
        "  --logprobs-top-k <K>     Top-K entries per step for --dump-logprobs (1..64, default: 20)\n"
        "  --dump-tokens <path>     Write generated token IDs to file\n"
        "  --dump-dflash2-taps <p>  Prefill-only dump of DFlash2 BF16 target taps (.taps) and exit\n"
        "  --bench-json <path>      Write benchmark metrics and generated_token_ids JSON\n"
        "  --debug-probes <csv>     Print intermediate 7-point layer probe stats to stderr\n"
        "  --bench                  Print machine-parseable key: value summary\n",
        prog);
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string tokenizer_dir;
    std::string ple_dir;
    std::string save_ple_fp8_path;
    std::string token_ids_str;
    std::string token_ids_file;
    std::string batch_prompts_file;
    std::string batch_cases_path;
    std::string eval_positions_str;
    std::string dump_logits_path;
    std::string dump_logprobs_path;
    std::string dump_tokens_path;
    std::string dump_dflash2_taps_path;
    std::string bench_json_path;
    uint32_t max_tokens = 64;
    uint32_t batch_size = 1;
    uint32_t bench_reps = 1;
    uint32_t logprobs_top_k = 20u;
    bool dump_all_logits = false;
    bool bench = false;
    bool prefill_chunk_explicit = false;
    bool mtp_explicit = false;
    bool draft_vocab_explicit = false;
    bool draft_vocab_auto_explicit = false;
    bool no_ple_q4 = false;
    bool no_moe_int3 = false;
    bool no_moe_int3_down = false;
    bool no_dense_rht = false;

    Qwen4RuntimeOptions opts;

    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing argument for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (strcmp(a, "--model") == 0) {
            model_path = need(a);
        } else if (strcmp(a, "--tokenizer-dir") == 0 || strcmp(a, "--tokenizer") == 0) {
            tokenizer_dir = need(a);
        } else if (strcmp(a, "--ple-dir") == 0) {
            ple_dir = need(a);
        } else if (strcmp(a, "--ple-fp8-file") == 0 || strcmp(a, "--ple-file") == 0) {
            opts.ple_fp8_file = need(a);
            opts.ple_fp8 = true;
        } else if (strcmp(a, "--ple-q4-file") == 0) {
            opts.ple_q4_file = need(a);
            opts.ple_fp8 = true;
            no_ple_q4 = false;
        } else if (strcmp(a, "--no-ple-q4") == 0) {
            opts.ple_q4_file.clear();
            no_ple_q4 = true;
        } else if (strcmp(a, "--moe-int3-file") == 0) {
            opts.moe_int3_file = need(a);
            no_moe_int3 = false;
        } else if (strcmp(a, "--no-moe-int3") == 0) {
            opts.moe_int3_file.clear();
            no_moe_int3 = true;
        } else if (strcmp(a, "--moe-int3-down-file") == 0) {
            opts.moe_int3_down_file = need(a);
            no_moe_int3_down = false;
        } else if (strcmp(a, "--no-moe-int3-down") == 0) {
            opts.moe_int3_down_file.clear();
            no_moe_int3_down = true;
        } else if (strcmp(a, "--dense-rht-file") == 0) {
            opts.dense_rht_file = need(a);
            no_dense_rht = false;
        } else if (strcmp(a, "--no-dense-rht") == 0) {
            opts.dense_rht_file.clear();
            no_dense_rht = true;
        } else if (strcmp(a, "--lm-pca32-file") == 0) {
            opts.lm_pca32_file = need(a);
        } else if (strcmp(a, "--think-topk-mode") == 0) {
            opts.think_topk_mode = (int)strtol(need(a), nullptr, 10);
        } else if (strcmp(a, "--ple-disk") == 0) {
            opts.ple_disk = true;
            opts.ple_fp8 = true;
        } else if (strcmp(a, "--save-ple-fp8") == 0) {
            save_ple_fp8_path = need(a);
        } else if (strcmp(a, "--ple-host-mapped") == 0) {
            opts.ple_host_mapped = true;
        } else if (strcmp(a, "--ple-fp8") == 0) {
            opts.ple_fp8 = true;
        } else if (strcmp(a, "--evict-pagecache") == 0) {
            opts.evict_pagecache = true;
        } else if (strcmp(a, "--verify-checksum") == 0) {
            opts.verify_checksum = true;
        } else if (strcmp(a, "--kv-fp8") == 0) {
            opts.kv_fp8 = true;
        } else if (strcmp(a, "--kv-nvfp4") == 0) {
            opts.kv_nvfp4 = true;
        } else if (strcmp(a, "--indexer-fp8") == 0) {
            opts.indexer_fp8 = true;
        } else if (strcmp(a, "--gdn-state-bf16") == 0) {
            opts.gdn_state_bf16 = true;
        } else if (strcmp(a, "--batch") == 0) {
            batch_size = (uint32_t)strtoul(need(a), nullptr, 10);
            if (batch_size < 1u || batch_size > 32u) {
                fprintf(stderr, "--batch must be in 1..32\n");
                return 1;
            }
            opts.max_batch = batch_size;
        } else if (strcmp(a, "--batch-prompts-file") == 0) {
            batch_prompts_file = need(a);
        } else if (strcmp(a, "--batch-cases") == 0) {
            batch_cases_path = need(a);
        } else if (strcmp(a, "--bench-reps") == 0) {
            bench_reps = std::max(1u, (uint32_t)strtoul(need(a), nullptr, 10));
        } else if (strcmp(a, "--token-ids") == 0) {
            token_ids_str = need(a);
        } else if (strcmp(a, "--token-ids-file") == 0) {
            token_ids_file = need(a);
        } else if (strcmp(a, "--max-tokens") == 0) {
            max_tokens = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--greedy") == 0) {
            opts.greedy = true;
            opts.temperature = 0.0f;
        } else if (strcmp(a, "--temp") == 0) {
            opts.temperature = strtof(need(a), nullptr);
            opts.greedy = (opts.temperature <= 0.0f);
        } else if (strcmp(a, "--top-k") == 0) {
            opts.top_k = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--top-p") == 0) {
            opts.top_p = strtof(need(a), nullptr);
        } else if (strcmp(a, "--min-p") == 0) {
            opts.min_p = strtof(need(a), nullptr);
        } else if (strcmp(a, "--seed") == 0) {
            opts.seed = strtoull(need(a), nullptr, 10);
        } else if (strcmp(a, "--mtp") == 0) {
            opts.mtp_depth = (uint32_t)strtoul(need(a), nullptr, 10);
            if (opts.mtp_depth > 3u) {
                fprintf(stderr, "--mtp must be in 0..3\n");
                return 1;
            }
            mtp_explicit = true;
        } else if (strcmp(a, "--mtp-adaptive") == 0) {
            opts.mtp_adaptive = true;
        } else if (strcmp(a, "--no-mtp-adaptive") == 0) {
            opts.mtp_adaptive = false;
        } else if (strcmp(a, "--draft-vocab") == 0) {
            const char* dv = need(a);
            if (strcmp(dv, "auto") == 0) {
                opts.draft_vocab = 65536u;
                opts.draft_vocab_auto = true;
                draft_vocab_auto_explicit = true;
            } else {
                opts.draft_vocab = (uint32_t)strtoul(dv, nullptr, 10);
            }
            draft_vocab_explicit = true;
        } else if (strcmp(a, "--draft-vocab-auto") == 0) {
            opts.draft_vocab_auto = true;
            draft_vocab_auto_explicit = true;
        } else if (strcmp(a, "--no-draft-vocab-auto") == 0) {
            opts.draft_vocab_auto = false;
            draft_vocab_auto_explicit = true;
        } else if (strcmp(a, "--dflash2") == 0 || strcmp(a, "--dflash2-dir") == 0) {
            opts.dflash2_dir = need(a);
        } else if (strcmp(a, "--dspark16-dir") == 0) {
            opts.dspark16_dir = need(a);
        } else if (strcmp(a, "--dflash2-fp8") == 0) {
            opts.dflash2_fp8 = true;
        } else if (strcmp(a, "--dflash2-nvfp4") == 0) {
            opts.dflash2_nvfp4 = true;
            opts.dflash2_fp8 = true; /* FP8 for remaining small projections (fc/conv/selector) */
        } else if (strcmp(a, "--dflash2-max-draft") == 0) {
            opts.dflash2_max_draft = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--dflash2-adaptive") == 0) {
            opts.dflash2_adaptive = true;
        } else if (strcmp(a, "--dflash2-tree-cap") == 0) {
            opts.dflash2_tree_cap = (int)strtol(need(a), nullptr, 10);
        } else if (strcmp(a, "--no-dflash2-tree") == 0) {
            opts.dflash2_tree_cap = 0;
        } else if (strcmp(a, "--dflash-full-head") == 0) {
            qwen4::dflash2_set_default_shortlist_vocab(0u);
        } else if (strcmp(a, "--dflash-shortlist") == 0) {
            qwen4::dflash2_set_default_shortlist_vocab((uint32_t)strtoul(need(a), nullptr, 10));
        } else if (strcmp(a, "--dflash2-mtp-fallback") == 0) {
            opts.dflash2_mtp_fallback = 1;
        } else if (strcmp(a, "--no-dflash2-mtp-fallback") == 0) {
            opts.dflash2_mtp_fallback = 0;
        } else if (strcmp(a, "--suffix-spec") == 0) {
            opts.suffix_spec = true;
        } else if (strcmp(a, "--suffix-min-match") == 0) {
            opts.suffix_min_match = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--steering-vec") == 0) {
            if (opts.steering_vec_paths.size() >= 8u) {
                fprintf(stderr, "At most 8 --steering-vec files may be preloaded\n");
                return 1;
            }
            opts.steering_vec_paths.emplace_back(need(a));
        } else if (strcmp(a, "--steering-proj") == 0) {
            opts.steering_default_proj = strtof(need(a), nullptr);
        } else if (strcmp(a, "--steering-add") == 0) {
            opts.steering_default_add = strtof(need(a), nullptr);
        } else if (strcmp(a, "--steering-decode-only") == 0) {
            opts.steering_decode_only = true;
        } else if (strcmp(a, "--no-steering-decode-only") == 0) {
            opts.steering_decode_only = false;
        } else if (strcmp(a, "--no-graph") == 0) {
            opts.use_cuda_graph = false;
        } else if (strcmp(a, "--max-ctx") == 0) {
            opts.max_ctx = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--prefill-chunk") == 0) {
            opts.prefill_chunk = (uint32_t)strtoul(need(a), nullptr, 10);
            prefill_chunk_explicit = true;
        } else if (strcmp(a, "--prefill-mode") == 0) {
            opts.prefill_mode = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--eval-positions") == 0) {
            eval_positions_str = need(a);
        } else if (strcmp(a, "--dump-logits") == 0) {
            dump_logits_path = need(a);
        } else if (strcmp(a, "--dump-all-logits") == 0) {
            dump_all_logits = true;
        } else if (strcmp(a, "--dump-logprobs") == 0) {
            dump_logprobs_path = need(a);
        } else if (strcmp(a, "--logprobs-top-k") == 0) {
            unsigned long v = strtoul(need(a), nullptr, 10);
            if (v < 1ul) v = 1ul;
            if (v > 64ul) v = 64ul;
            logprobs_top_k = (uint32_t)v;
        } else if (strcmp(a, "--dump-tokens") == 0) {
            dump_tokens_path = need(a);
        } else if (strcmp(a, "--dump-dflash2-taps") == 0) {
            dump_dflash2_taps_path = need(a);
        } else if (strcmp(a, "--bench-json") == 0) {
            bench_json_path = need(a);
        } else if (strcmp(a, "--bench") == 0) {
            bench = true;
        } else if (strcmp(a, "--debug-probes") == 0) {
            std::vector<int32_t> tmp_p;
            if (!qwen4_parse_token_ids_str(need(a), tmp_p)) {
                fprintf(stderr, "Failed to parse --debug-probes\n");
                return 1;
            }
            for (int32_t p : tmp_p) {
                if (p >= 0) opts.debug_probe_positions.push_back((uint32_t)p);
            }
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", a);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (opts.mtp_adaptive && !mtp_explicit) {
        opts.mtp_depth = 3u;
    }
    if (opts.mtp_adaptive && !draft_vocab_explicit) {
        opts.draft_vocab = 65536u;
        if (!draft_vocab_auto_explicit) opts.draft_vocab_auto = true;
    }

    if (!save_ple_fp8_path.empty()) {
        if (ple_dir.empty()) {
            fprintf(stderr, "Error: --save-ple-fp8 requires --ple-dir <hf_dir>\n");
            return 1;
        }
        return qwen4_convert_ple_to_fp8_file(ple_dir.c_str(), save_ple_fp8_path.c_str()) ? 0 : 1;
    }

    if (model_path.empty()) {
        fprintf(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 1;
    }

    /* Env-gated companion sidecar auto-discovery next to --model for CLI parity */
    {
        auto env_on = [](const char* k, bool def) -> bool {
            const char* v = std::getenv(k);
            if (!v || !*v) return def;
            return !(v[0] == '0' && v[1] == '\0');
        };
        auto file_exists = [](const std::string& p) -> bool {
            FILE* f = fopen(p.c_str(), "rb");
            if (!f) return false;
            fclose(f);
            return true;
        };
        const size_t sl = model_path.find_last_of('/');
        const std::string mdir = (sl == std::string::npos) ? std::string(".") : model_path.substr(0, sl);
        if (!no_ple_q4 && !opts.ple_disk && opts.ple_q4_file.empty() && opts.ple_fp8_file.empty() &&
            ple_dir.empty()) {
            const std::string p_q4  = mdir + "/qwen4_ple_q4.bin";
            const std::string p_fp8 = mdir + "/qwen4_ple_fp8.bin";
            if (env_on("SPARKLES_PLE_Q4", false) && file_exists(p_q4)) {
                opts.ple_q4_file = p_q4;
                opts.ple_fp8 = true;
            } else if (!file_exists(p_fp8) && file_exists(p_q4)) {
                opts.ple_q4_file = p_q4;
                opts.ple_fp8 = true;
            }
        }
        if (!no_moe_int3 && opts.moe_int3_file.empty() && env_on("SPARKLES_MOE_INT3", true)) {
            const std::string p = mdir + "/qwen4_moe_int3_gu.bin";
            if (file_exists(p)) opts.moe_int3_file = p;
        }
        if (!no_moe_int3_down && opts.moe_int3_down_file.empty() && env_on("SPARKLES_MOE_INT3_DOWN", true)) {
            const std::string p = mdir + "/qwen4_moe_int3_down.bin";
            if (file_exists(p)) opts.moe_int3_down_file = p;
        }
        if (!no_dense_rht && opts.dense_rht_file.empty() && env_on("SPARKLES_DENSE_RHT", true)) {
            const std::string p = mdir + "/qwen4_dense_rht_nvfp4.bin";
            if (file_exists(p)) opts.dense_rht_file = p;
        }
        if (opts.lm_pca32_file.empty() && env_on("SPARKLES_LM_HEAD_PCA32", false)) {
            const std::string p = mdir + "/qwen4_lm_pca32.bin";
            if (file_exists(p)) opts.lm_pca32_file = p;
        }
    }

    std::vector<int32_t> prompt_tokens;
    std::vector<std::vector<int32_t>> batch_prompts;
    std::vector<std::vector<int32_t>> dump_sequences;
    const bool dump_taps_mode = !dump_dflash2_taps_path.empty();
    const bool batch_cases_mode = !batch_cases_path.empty();
    sparkles::BatchCasesManifest batch_manifest{};
    sparkles::Qwen4Tokenizer qwen_tok;
    bool qwen_tok_loaded = false;

    auto try_load_qwen_tokenizer = [&]() {
        if (qwen_tok_loaded) return;
        std::vector<std::string> cand_dirs;
        if (!tokenizer_dir.empty()) cand_dirs.push_back(tokenizer_dir);
        if (!ple_dir.empty()) cand_dirs.push_back(ple_dir);
        cand_dirs.push_back(model_path);
        const size_t slash = model_path.find_last_of('/');
        if (slash != std::string::npos && slash > 0u) {
            cand_dirs.push_back(model_path.substr(0u, slash));
        }
        for (const auto& d : cand_dirs) {
            if (!d.empty() && qwen_tok.load(d)) {
                qwen_tok_loaded = true;
                break;
            }
        }
    };

    if (batch_cases_mode) {
        if (batch_size > 1u) {
            fprintf(stderr, "Error: --batch-cases requires --batch 1\n");
            return 1;
        }
        if (dump_taps_mode) {
            fprintf(stderr, "Error: --batch-cases cannot be combined with --dump-dflash2-taps\n");
            return 1;
        }
        std::string merr;
        if (!sparkles::load_batch_cases_manifest(batch_cases_path, batch_manifest, &merr)) {
            fprintf(stderr, "Error: %s\n", merr.c_str());
            return 1;
        }
        try_load_qwen_tokenizer();
        for (size_t ci = 0u; ci < batch_manifest.cases.size(); ++ci) {
            auto& c = batch_manifest.cases[ci];
            if (!c.has_token_ids) {
                if (!qwen_tok_loaded) {
                    fprintf(stderr,
                            "Error: cases[%zu] ('%s') uses 'prompt' without 'token_ids', "
                            "but Qwen4 tokenizer could not be loaded (pass --tokenizer-dir <dir>)\n",
                            ci, c.name.c_str());
                    return 1;
                }
                if (c.raw_prompt) {
                    c.token_ids = qwen_tok.encode(c.prompt, /*allow_special=*/true);
                } else {
                    sparkles::ChatMessage user_msg{};
                    user_msg.role = "user";
                    user_msg.content = c.prompt;
                    c.token_ids = qwen_tok.apply_chat_template({user_msg}).token_ids;
                }
                if (c.token_ids.empty()) {
                    fprintf(stderr, "Error: cases[%zu] ('%s') prompt produced zero tokens\n",
                            ci, c.name.c_str());
                    return 1;
                }
                c.has_token_ids = true;
            }
        }
        prompt_tokens = batch_manifest.cases[0].token_ids;
    } else if (!batch_prompts_file.empty()) {
        std::vector<std::vector<int32_t>> loaded;
        if (!load_batch_prompts_file(batch_prompts_file.c_str(), loaded) || loaded.empty()) {
            fprintf(stderr, "Failed to read prompts from %s\n", batch_prompts_file.c_str());
            return 1;
        }
        if (dump_taps_mode) {
            dump_sequences = std::move(loaded);
            prompt_tokens = dump_sequences[0];
        } else {
            batch_prompts.reserve(batch_size);
            for (uint32_t s = 0; s < batch_size; ++s) {
                batch_prompts.push_back(loaded[s % loaded.size()]);
            }
            prompt_tokens = batch_prompts[0];
        }
    } else if (!token_ids_file.empty()) {
        if (!qwen4_load_token_ids_file(token_ids_file.c_str(), prompt_tokens)) {
            fprintf(stderr, "Failed to read token IDs from %s\n", token_ids_file.c_str());
            return 1;
        }
        if (dump_taps_mode) {
            dump_sequences.push_back(prompt_tokens);
        } else if (batch_size > 1u) {
            batch_prompts.assign(batch_size, prompt_tokens);
        }
    } else if (!token_ids_str.empty()) {
        if (!qwen4_parse_token_ids_str(token_ids_str, prompt_tokens)) {
            fprintf(stderr, "Failed to parse --token-ids '%s'\n", token_ids_str.c_str());
            return 1;
        }
        if (dump_taps_mode) {
            dump_sequences.push_back(prompt_tokens);
        } else if (batch_size > 1u) {
            batch_prompts.assign(batch_size, prompt_tokens);
        }
    } else {
        fprintf(stderr, "Error: specify --token-ids, --token-ids-file, --batch-prompts-file, or --batch-cases\n");
        return 1;
    }

    std::vector<uint32_t> eval_positions;
    if (!eval_positions_str.empty()) {
        std::vector<int32_t> parsed;
        if (!qwen4_parse_token_ids_str(eval_positions_str, parsed)) {
            fprintf(stderr, "Failed to parse --eval-positions '%s'\n", eval_positions_str.c_str());
            return 1;
        }
        eval_positions.reserve(parsed.size());
        for (int32_t p : parsed) {
            if (p < 0 || (size_t)p >= prompt_tokens.size()) {
                fprintf(stderr, "Error: --eval-positions value %d out of range [0, %zu)\n",
                        p, prompt_tokens.size());
                return 1;
            }
            eval_positions.push_back((uint32_t)p);
        }
    }

    size_t max_prompt_len = prompt_tokens.size();
    size_t total_batch_prompt_tokens = 0u;
    if (batch_cases_mode) {
        size_t max_case_ctx = 0u;
        for (const auto& c : batch_manifest.cases) {
            const uint32_t c_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            max_prompt_len = std::max(max_prompt_len, c.token_ids.size());
            max_case_ctx = std::max(max_case_ctx, c.token_ids.size() + (size_t)c_max_tok);
        }
        if (max_case_ctx > opts.max_ctx) {
            opts.max_ctx = (uint32_t)(max_case_ctx + 64u);
        }
    } else if (dump_taps_mode) {
        for (const auto& ds : dump_sequences) {
            max_prompt_len = std::max(max_prompt_len, ds.size());
        }
        if (max_prompt_len > opts.max_ctx) {
            opts.max_ctx = (uint32_t)(max_prompt_len + 64u);
        }
        opts.use_cuda_graph = false;
    } else {
        for (const auto& bp : batch_prompts) {
            max_prompt_len = std::max(max_prompt_len, bp.size());
            total_batch_prompt_tokens += bp.size();
        }
        if (max_prompt_len + max_tokens > opts.max_ctx) {
            opts.max_ctx = (uint32_t)(max_prompt_len + max_tokens + 64u);
        }
    }
    if (!prefill_chunk_explicit) {
        if (batch_size > 1u && total_batch_prompt_tokens > 1024u) {
            /* Pack multi-request prompts into one ragged super-batch up to 16K (or 8K at >64K ctx) */
            const size_t max_super = (opts.max_ctx > 65536u) ? 8192u : 16384u;
            const size_t aligned = ((total_batch_prompt_tokens + 1023u) / 1024u) * 1024u;
            opts.prefill_chunk = (uint32_t)std::min(max_super, std::max<size_t>(2048u, aligned));
        } else if (max_prompt_len >= 6144u && opts.max_ctx <= 262144u) {
            opts.prefill_chunk = 8192u;
        } else if (max_prompt_len >= 3072u) {
            opts.prefill_chunk = 4096u;
        } else if (max_prompt_len > 1024u) {
            opts.prefill_chunk = 2048u;
        }
    }

    if (batch_size > 4u && (!opts.dflash2_dir.empty() || opts.suffix_spec)) {
        fprintf(stderr,
                "Warning: batched --dflash2 / --suffix-spec are supported for --batch 1..4 "
                "(got --batch %u); skipping DFlash2 load and disabling SuffixIndex.\n",
                batch_size);
        opts.dflash2_dir.clear();
        opts.dflash2_fp8 = false;
        opts.dflash2_nvfp4 = false;
        opts.dflash2_max_draft = 0u;
        opts.dflash2_adaptive = false;
        opts.dflash2_mtp_fallback = 0;
        opts.suffix_spec = false;
    }
    if (batch_size > 1u && opts.mtp_depth > 0u) {
        if (batch_size > 32u) {
            fprintf(stderr,
                    "Warning: batched MTP speculative decoding is supported for --batch 2..32 "
                    "(got --batch %u); disabling --mtp.\n",
                    batch_size);
            opts.mtp_depth = 0u;
        } else if (opts.mtp_depth > 3u) {
            fprintf(stderr,
                    "Warning: batched MTP speculative decoding supports --mtp 1..3 (got --mtp %u); "
                    "clamping to --mtp 3.\n",
                    opts.mtp_depth);
            opts.mtp_depth = 3u;
        }
    }

    if (!dump_logprobs_path.empty()) {
        if (batch_size > 1u) {
            fprintf(stderr, "Error: --dump-logprobs is only supported with --batch 1\n");
            return 1;
        }
        if (!eval_positions.empty()) {
            fprintf(stderr, "Error: --dump-logprobs cannot be combined with --eval-positions\n");
            return 1;
        }
    }

    double load_s = 0.0;
    Qwen4Engine* eng = qwen4_engine_load(
        model_path.c_str(),
        ple_dir.empty() ? nullptr : ple_dir.c_str(),
        opts,
        &load_s);
    if (!eng) {
        fprintf(stderr, "Failed to load model %s\n", model_path.c_str());
        return 1;
    }

    if (batch_cases_mode) {
        const Qwen4CaseRuntimeState base_state = qwen4_engine_get_case_runtime_state(eng);
        const uint32_t V = qwen4_engine_config(eng).vocab_size;
        std::vector<sparkles::BatchCaseResult> case_results;
        case_results.reserve(batch_manifest.cases.size());

        printf("load_s: %.4f\n", load_s);
        for (size_t ci = 0u; ci < batch_manifest.cases.size(); ++ci) {
            const auto& c = batch_manifest.cases[ci];
            Qwen4CaseRuntimeState cs = base_state;
            if (c.has_temp) {
                cs.temperature = c.temp;
                if (!c.has_greedy) cs.greedy = (c.temp <= 0.0f);
            }
            if (c.has_greedy) {
                cs.greedy = c.greedy;
                if (c.greedy) cs.temperature = 0.0f;
            }
            if (c.has_top_p) cs.top_p = c.top_p;
            if (c.has_top_k) cs.top_k = c.top_k;
            if (c.has_min_p) cs.min_p = c.min_p;
            if (c.has_seed)  cs.seed  = c.seed;
            if (c.has_no_mtp && c.no_mtp) {
                cs.mtp_depth = 0u;
            } else if (c.has_mtp_depth && c.mtp_depth >= 0) {
                cs.mtp_depth = (uint32_t)c.mtp_depth;
            }
            if (c.has_no_dflash) cs.allow_dflash2 = !c.no_dflash;
            if (c.has_no_suffix) cs.allow_suffix  = !c.no_suffix && base_state.allow_suffix;

            qwen4_engine_set_case_runtime_state(eng, cs);
            qwen4_engine_reset(eng);

            const uint32_t case_max_tok = c.prefill_only ? 0u : (c.has_max_tokens ? c.max_tokens : max_tokens);
            const uint32_t case_lp_k    = c.has_logprobs_top_k ? c.logprobs_top_k : logprobs_top_k;
            const bool want_lp          = !c.dump_logprobs.empty();
            const std::string tmp_logits = want_lp ? (c.dump_logprobs + ".logits.tmp") : std::string();

            std::vector<int32_t> case_out;
            Qwen4BenchStats cstats{};
            const auto t_wall0 = std::chrono::steady_clock::now();
            bool case_ok = qwen4_engine_generate(
                eng,
                c.token_ids,
                case_max_tok,
                case_out,
                &cstats,
                want_lp ? tmp_logits.c_str() : nullptr,
                want_lp,
                nullptr);

            if (case_ok && want_lp) {
                std::vector<LogprobStepRecord> lp_steps;
                if (!case_out.empty()) {
                    FILE* lf = fopen(tmp_logits.c_str(), "rb");
                    if (!lf) {
                        fprintf(stderr, "Failed to read dumped logits for case '%s' from %s\n",
                                c.name.c_str(), tmp_logits.c_str());
                        case_ok = false;
                    } else {
                        std::vector<float> row(V);
                        lp_steps.reserve(case_out.size());
                        for (size_t step = 0u; step < case_out.size(); ++step) {
                            if (fread(row.data(), sizeof(float), V, lf) != V) {
                                fprintf(stderr, "Short read on logits file for case '%s' at step %zu\n",
                                        c.name.c_str(), step);
                                case_ok = false;
                                break;
                            }
                            lp_steps.push_back(compute_step_logprobs(
                                (uint32_t)step, row.data(), V, case_out[step], case_lp_k));
                        }
                        fclose(lf);
                    }
                }
                std::remove(tmp_logits.c_str());
                if (case_ok) {
                    const std::string gen_text = qwen_tok_loaded
                        ? qwen_tok.decode(case_out, /*skip_special=*/false)
                        : std::string();
                    if (!write_logprobs_json(
                            c.dump_logprobs.c_str(),
                            "qwen4",
                            case_lp_k,
                            c.token_ids,
                            case_out,
                            gen_text,
                            lp_steps)) {
                        fprintf(stderr, "Failed to write dump_logprobs JSON for case '%s' to %s\n",
                                c.name.c_str(), c.dump_logprobs.c_str());
                        case_ok = false;
                    }
                }
            } else if (want_lp) {
                std::remove(tmp_logits.c_str());
            }

            if (case_ok && !c.dump_tokens.empty()) {
                FILE* tf = fopen(c.dump_tokens.c_str(), "w");
                if (!tf) {
                    fprintf(stderr, "Failed to open dump_tokens file for case '%s': %s\n",
                            c.name.c_str(), c.dump_tokens.c_str());
                    case_ok = false;
                } else {
                    for (size_t i = 0u; i < case_out.size(); ++i) {
                        fprintf(tf, "%s%d", i ? " " : "", case_out[i]);
                    }
                    if (!case_out.empty()) fprintf(tf, "\n");
                    fclose(tf);
                }
            }

            qwen4_engine_set_case_runtime_state(eng, base_state);
            const double wall_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_wall0).count();

            if (!case_ok) {
                fprintf(stderr, "Batch case %zu ('%s') failed\n", ci, c.name.c_str());
                qwen4_engine_free(eng);
                return 1;
            }

            sparkles::BatchCaseResult res{};
            res.name          = c.name;
            res.prompt_tokens = (uint32_t)c.token_ids.size();
            res.gen_tokens    = (uint32_t)case_out.size();
            res.prefill_ms    = cstats.prefill_ms;
            res.prefill_tok_s = (cstats.prefill_ms > 0.0)
                ? (1000.0 * (double)cstats.prefill_tokens / cstats.prefill_ms) : 0.0;
            res.decode_ms     = cstats.decode_ms;
            res.decode_tok_s  = (cstats.decode_ms > 0.0)
                ? (1000.0 * (double)cstats.decode_tokens / cstats.decode_ms) : 0.0;
            res.wall_ms       = wall_ms;
            res.tokens        = std::move(case_out);
            printf("case[%zu] %s: prompt=%u gen=%u prefill=%.2fms (%.1f tok/s) decode=%.2fms (%.1f tok/s) wall=%.2fms\n",
                   ci, res.name.c_str(), res.prompt_tokens, res.gen_tokens,
                   res.prefill_ms, res.prefill_tok_s, res.decode_ms, res.decode_tok_s, res.wall_ms);
            case_results.push_back(std::move(res));
        }

        const std::string summary_path = !batch_manifest.summary_out.empty()
            ? batch_manifest.summary_out : bench_json_path;
        if (!summary_path.empty()) {
            if (!sparkles::write_batch_cases_summary_json(summary_path, "qwen4", load_s, case_results)) {
                fprintf(stderr, "Failed to write batch-cases summary JSON to %s\n", summary_path.c_str());
                qwen4_engine_free(eng);
                return 1;
            }
        }
        qwen4_engine_free(eng);
        return 0;
    }

    if (dump_taps_mode) {
        uint64_t total_tokens = 0ull;
        for (const auto& ds : dump_sequences) total_tokens += (uint64_t)ds.size();
        const auto t0 = std::chrono::steady_clock::now();
        const bool dump_ok = qwen4_engine_dump_dflash2_taps(
            eng, dump_sequences, dump_dflash2_taps_path.c_str());
        const auto t1 = std::chrono::steady_clock::now();
        qwen4_engine_free(eng);
        if (!dump_ok) {
            fprintf(stderr, "Failed to dump DFlash2 taps to %s\n", dump_dflash2_taps_path.c_str());
            return 1;
        }
        const double wall_s = std::chrono::duration<double>(t1 - t0).count();
        const double tok_s  = (wall_s > 0.0) ? ((double)total_tokens / wall_s) : 0.0;
        uint64_t file_bytes = 0ull;
        struct stat st{};
        if (stat(dump_dflash2_taps_path.c_str(), &st) == 0) {
            file_bytes = (uint64_t)st.st_size;
        }
        printf("dump_dflash2_taps: %s\n", dump_dflash2_taps_path.c_str());
        printf("load_s: %.4f\n", load_s);
        printf("num_seqs: %zu\n", dump_sequences.size());
        printf("total_tokens: %llu\n", (unsigned long long)total_tokens);
        printf("wall_s: %.4f\n", wall_s);
        printf("tok_s: %.2f\n", tok_s);
        printf("file_bytes: %llu (%.2f MiB)\n",
               (unsigned long long)file_bytes, (double)file_bytes / (1024.0 * 1024.0));
        return 0;
    }

    std::vector<int32_t> output_tokens;
    std::vector<std::vector<int32_t>> batch_outputs;
    Qwen4BenchStats stats{};
    stats.load_s = load_s;

    bool ok = true;
    if (batch_size > 1u) {
        std::vector<double> agg_toks_s_runs, prefill_toks_s_runs, dec_ms_runs, pref_ms_runs;
        double cap_ms_first = 0.0;
        for (uint32_t rep = 0; rep < bench_reps; ++rep) {
            Qwen4BenchStats rstats{};
            ok = qwen4_engine_generate_batch(eng, batch_prompts, max_tokens, batch_outputs, &rstats);
            if (!ok) break;
            if (rep == 0u) cap_ms_first = rstats.graph_capture_ms;
            const double p_tps = rstats.prefill_ms > 0.0 ? (1000.0 * rstats.prefill_tokens / rstats.prefill_ms) : 0.0;
            const double d_tps = rstats.decode_ms > 0.0 ? (1000.0 * rstats.decode_tokens / rstats.decode_ms) : 0.0;
            prefill_toks_s_runs.push_back(p_tps);
            agg_toks_s_runs.push_back(d_tps);
            pref_ms_runs.push_back(rstats.prefill_ms);
            dec_ms_runs.push_back(rstats.decode_ms);
            stats = rstats;
        }
        if (ok && bench_reps > 1u) {
            /* Take median of warm runs (drop rep 0 if bench_reps >= 3, or median of all if 2) */
            auto median_of = [](std::vector<double> v) -> double {
                if (v.size() >= 3u) v.erase(v.begin());
                std::sort(v.begin(), v.end());
                const size_t n = v.size();
                return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
            };
            const double med_pref_tps = median_of(prefill_toks_s_runs);
            const double med_agg_tps  = median_of(agg_toks_s_runs);
            stats.prefill_ms = (med_pref_tps > 0.0) ? (1000.0 * stats.prefill_tokens / med_pref_tps) : median_of(pref_ms_runs);
            stats.decode_ms  = (med_agg_tps > 0.0)  ? (1000.0 * stats.decode_tokens  / med_agg_tps)  : median_of(dec_ms_runs);
            stats.graph_capture_ms = cap_ms_first;
        }
        stats.load_s = load_s;
        if (ok && !batch_outputs.empty()) output_tokens = batch_outputs[0];
    } else {
        std::vector<double> dec_tps_runs, pref_tps_runs;
        double cap_ms_first = 0.0;
        const bool want_logprobs = !dump_logprobs_path.empty();
        const bool temp_logits_file = want_logprobs && dump_logits_path.empty();
        const std::string effective_logits_path = temp_logits_file
            ? (dump_logprobs_path + ".logits.tmp")
            : dump_logits_path;
        const bool effective_dump_all = dump_all_logits || want_logprobs;
        for (uint32_t rep = 0; rep < bench_reps; ++rep) {
            Qwen4BenchStats rstats{};
            const bool is_last_rep = (rep + 1u == bench_reps);
            ok = qwen4_engine_generate(
                eng,
                prompt_tokens,
                max_tokens,
                output_tokens,
                &rstats,
                (is_last_rep && !effective_logits_path.empty()) ? effective_logits_path.c_str() : nullptr,
                effective_dump_all,
                eval_positions.empty() ? nullptr : &eval_positions);
            if (!ok) break;
            if (rep == 0u) cap_ms_first = rstats.graph_capture_ms;
            pref_tps_runs.push_back(rstats.prefill_ms > 0.0 ? (1000.0 * rstats.prefill_tokens / rstats.prefill_ms) : 0.0);
            dec_tps_runs.push_back(rstats.decode_ms > 0.0 ? (1000.0 * rstats.decode_tokens / rstats.decode_ms) : 0.0);
            stats = rstats;
        }
        if (ok && want_logprobs) {
            const uint32_t V = qwen4_engine_config(eng).vocab_size;
            std::vector<LogprobStepRecord> lp_steps;
            if (!output_tokens.empty()) {
                FILE* lf = fopen(effective_logits_path.c_str(), "rb");
                if (!lf) {
                    fprintf(stderr, "Failed to read dumped logits for --dump-logprobs from %s\n",
                            effective_logits_path.c_str());
                    ok = false;
                } else {
                    std::vector<float> row(V);
                    lp_steps.reserve(output_tokens.size());
                    for (size_t step = 0u; step < output_tokens.size(); ++step) {
                        if (fread(row.data(), sizeof(float), V, lf) != V) {
                            fprintf(stderr, "Short read on logits file at step %zu (expected %zu steps)\n",
                                    step, output_tokens.size());
                            ok = false;
                            break;
                        }
                        lp_steps.push_back(compute_step_logprobs(
                            (uint32_t)step, row.data(), V, output_tokens[step], logprobs_top_k));
                    }
                    fclose(lf);
                }
            }
            if (temp_logits_file) {
                std::remove(effective_logits_path.c_str());
            }
            if (ok) {
                if (!write_logprobs_json(
                        dump_logprobs_path.c_str(),
                        "qwen4",
                        logprobs_top_k,
                        prompt_tokens,
                        output_tokens,
                        std::string(),
                        lp_steps)) {
                    fprintf(stderr, "Failed to write --dump-logprobs JSON to %s\n",
                            dump_logprobs_path.c_str());
                    ok = false;
                }
            }
        } else if (temp_logits_file) {
            std::remove(effective_logits_path.c_str());
        }
        if (ok && bench_reps > 1u) {
            auto median_of = [](std::vector<double> v) -> double {
                if (v.size() >= 3u) v.erase(v.begin());
                std::sort(v.begin(), v.end());
                const size_t n = v.size();
                return (n & 1u) ? v[n / 2u] : 0.5 * (v[n / 2u - 1u] + v[n / 2u]);
            };
            const double med_p = median_of(pref_tps_runs);
            const double med_d = median_of(dec_tps_runs);
            if (med_p > 0.0) stats.prefill_ms = 1000.0 * stats.prefill_tokens / med_p;
            if (med_d > 0.0) stats.decode_ms  = 1000.0 * stats.decode_tokens  / med_d;
            stats.graph_capture_ms = cap_ms_first;
        }
        stats.load_s = load_s;
    }

    if (!ok) {
        fprintf(stderr, "Generation failed\n");
        qwen4_engine_free(eng);
        return 1;
    }

    const double prefill_tok_s  = stats.prefill_ms > 0.0 ? (1000.0 * stats.prefill_tokens / stats.prefill_ms) : 0.0;
    const double decode_tok_s   = stats.decode_ms > 0.0 ? (1000.0 * stats.decode_tokens / stats.decode_ms) : 0.0;
    const double per_user_tok_s = decode_tok_s / (double)batch_size;
    const double mtp_accept     = stats.mtp_drafted > 0 ? ((double)stats.mtp_accepted / (double)stats.mtp_drafted) : 0.0;
    const double mtp_per_cycle  = stats.mtp_cycles > 0 ? ((double)stats.mtp_accepted / (double)stats.mtp_cycles) : 0.0;
    const double avg_accept     = stats.mtp_cycles > 0 ? ((double)(stats.mtp_accepted + stats.mtp_cycles) / (double)stats.mtp_cycles) : 0.0;

    if (!dump_tokens_path.empty()) {
        FILE* tf = fopen(dump_tokens_path.c_str(), "w");
        if (!tf) {
            fprintf(stderr, "Failed to open --dump-tokens file %s\n", dump_tokens_path.c_str());
            qwen4_engine_free(eng);
            return 1;
        }
        if (batch_size > 1u) {
            for (uint32_t s = 0; s < batch_outputs.size(); ++s) {
                for (size_t i = 0; i < batch_outputs[s].size(); ++i) {
                    fprintf(tf, "%s%d", i ? " " : "", batch_outputs[s][i]);
                }
                fprintf(tf, "\n");
            }
        } else {
            for (size_t i = 0; i < output_tokens.size(); ++i) {
                fprintf(tf, "%s%d", i ? " " : "", output_tokens[i]);
            }
            if (!output_tokens.empty()) fprintf(tf, "\n");
        }
        fclose(tf);
    }

    if (!bench_json_path.empty()) {
        FILE* jf = fopen(bench_json_path.c_str(), "w");
        if (!jf) {
            fprintf(stderr, "Failed to open --bench-json file %s\n", bench_json_path.c_str());
            qwen4_engine_free(eng);
            return 1;
        }
        fprintf(jf, "{\n");
        fprintf(jf, "  \"batch_size\": %u,\n", batch_size);
        fprintf(jf, "  \"load_s\": %.6f,\n", stats.load_s);
        fprintf(jf, "  \"graph_capture_ms\": %.3f,\n", stats.graph_capture_ms);
        fprintf(jf, "  \"prefill_tokens\": %u,\n", stats.prefill_tokens);
        fprintf(jf, "  \"prefill_ms\": %.3f,\n", stats.prefill_ms);
        fprintf(jf, "  \"prefill_tok_s\": %.3f,\n", prefill_tok_s);
        fprintf(jf, "  \"decode_tokens\": %u,\n", stats.decode_tokens);
        fprintf(jf, "  \"decode_ms\": %.3f,\n", stats.decode_ms);
        fprintf(jf, "  \"decode_tok_s\": %.3f,\n", decode_tok_s);
        fprintf(jf, "  \"agg_decode_tok_s\": %.3f,\n", decode_tok_s);
        fprintf(jf, "  \"per_user_decode_tok_s\": %.3f,\n", per_user_tok_s);
        fprintf(jf, "  \"c1_tok_s\": %.3f,\n", decode_tok_s);
        fprintf(jf, "  \"mtp_drafted\": %llu,\n", (unsigned long long)stats.mtp_drafted);
        fprintf(jf, "  \"mtp_accepted\": %llu,\n", (unsigned long long)stats.mtp_accepted);
        fprintf(jf, "  \"mtp_cycles\": %llu,\n", (unsigned long long)stats.mtp_cycles);
        fprintf(jf, "  \"mtp_accept_rate\": %.4f,\n", mtp_accept);
        if (stats.mtp_cycles > 0) {
            fprintf(jf, "  \"mtp_accepted_per_cycle\": %.4f,\n", mtp_per_cycle);
            fprintf(jf, "  \"avg_accept\": %.4f,\n", avg_accept);
        }
        if (stats.mtp_k1_cycles > 0 || stats.mtp_k2_cycles > 0 || stats.mtp_k3_cycles > 0) {
            fprintf(jf, "  \"mtp_k1_cycles\": %llu,\n", (unsigned long long)stats.mtp_k1_cycles);
            fprintf(jf, "  \"mtp_k2_cycles\": %llu,\n", (unsigned long long)stats.mtp_k2_cycles);
            fprintf(jf, "  \"mtp_k3_cycles\": %llu,\n", (unsigned long long)stats.mtp_k3_cycles);
        }
        if (stats.draft_vocab_total_cycles > 0) {
            const double esc_frac = (double)stats.draft_vocab_escalated_cycles / (double)stats.draft_vocab_total_cycles;
            fprintf(jf, "  \"draft_vocab_escalated_cycles\": %llu,\n", (unsigned long long)stats.draft_vocab_escalated_cycles);
            fprintf(jf, "  \"draft_vocab_total_cycles\": %llu,\n", (unsigned long long)stats.draft_vocab_total_cycles);
            fprintf(jf, "  \"draft_vocab_escalated_frac\": %.4f,\n", esc_frac);
        }
        if (stats.dflash2_hits > 0 || stats.suffix_hits > 0 || stats.mtp_fallback_hits > 0) {
            fprintf(jf, "  \"dflash2_hits\": %llu,\n", (unsigned long long)stats.dflash2_hits);
            fprintf(jf, "  \"suffix_hits\": %llu,\n", (unsigned long long)stats.suffix_hits);
            fprintf(jf, "  \"mtp_fallback_hits\": %llu,\n", (unsigned long long)stats.mtp_fallback_hits);
            if (stats.dflash2_hits > 0 && stats.dflash2_draft_ms > 0.0) {
                fprintf(jf, "  \"dflash2_avg_draft_ms\": %.4f,\n", stats.dflash2_draft_ms / (double)stats.dflash2_hits);
            }
        }
        fprintf(jf, "  \"peak_gpu_gb\": %.3f,\n", stats.peak_gpu_gb);
        if (batch_size > 1u) {
            fprintf(jf, "  \"batch_generated_token_ids\": [\n");
            for (uint32_t s = 0; s < batch_outputs.size(); ++s) {
                fprintf(jf, "    [");
                for (size_t i = 0; i < batch_outputs[s].size(); ++i) {
                    fprintf(jf, "%s%d", i ? ", " : "", batch_outputs[s][i]);
                }
                fprintf(jf, "]%s\n", (s + 1u < batch_outputs.size()) ? "," : "");
            }
            fprintf(jf, "  ],\n");
        }
        fprintf(jf, "  \"generated_token_ids\": [");
        for (size_t i = 0; i < output_tokens.size(); ++i) {
            fprintf(jf, "%s%d", i ? ", " : "", output_tokens[i]);
        }
        fprintf(jf, "]\n}\n");
        fclose(jf);
    }

    if (bench) {
        printf("batch_size: %u\n", batch_size);
        printf("load_s: %.4f\n", stats.load_s);
        printf("graph_capture_ms: %.3f\n", stats.graph_capture_ms);
        printf("prefill_tokens: %u\n", stats.prefill_tokens);
        printf("prefill_ms: %.3f\n", stats.prefill_ms);
        printf("prefill_tok_s: %.2f\n", prefill_tok_s);
        printf("decode_tokens: %u\n", stats.decode_tokens);
        printf("decode_ms: %.3f\n", stats.decode_ms);
        printf("decode_tok_s: %.2f\n", decode_tok_s);
        if (batch_size > 1u) {
            printf("agg_decode_tok_s: %.2f\n", decode_tok_s);
            printf("per_user_decode_tok_s: %.2f\n", per_user_tok_s);
        }
        printf("mtp_accept_rate: %.4f\n", mtp_accept);
        if (stats.mtp_cycles > 0) {
            printf("mtp_accepted_per_cycle: %.4f\n", mtp_per_cycle);
            printf("avg_accept: %.4f\n", avg_accept);
        }
        if (stats.mtp_k1_cycles > 0 || stats.mtp_k2_cycles > 0 || stats.mtp_k3_cycles > 0) {
            printf("mtp_k1_cycles: %llu\n", (unsigned long long)stats.mtp_k1_cycles);
            printf("mtp_k2_cycles: %llu\n", (unsigned long long)stats.mtp_k2_cycles);
            printf("mtp_k3_cycles: %llu\n", (unsigned long long)stats.mtp_k3_cycles);
        }
        if (stats.draft_vocab_total_cycles > 0) {
            const double esc_frac = (double)stats.draft_vocab_escalated_cycles / (double)stats.draft_vocab_total_cycles;
            printf("draft_vocab_escalated_cycles: %llu\n", (unsigned long long)stats.draft_vocab_escalated_cycles);
            printf("draft_vocab_total_cycles: %llu\n", (unsigned long long)stats.draft_vocab_total_cycles);
            printf("draft_vocab_escalated_frac: %.4f\n", esc_frac);
        }
        if (stats.dflash2_hits > 0 || stats.suffix_hits > 0 || stats.mtp_fallback_hits > 0) {
            printf("dflash2_hits: %llu\n", (unsigned long long)stats.dflash2_hits);
            printf("suffix_hits: %llu\n", (unsigned long long)stats.suffix_hits);
            printf("mtp_fallback_hits: %llu\n", (unsigned long long)stats.mtp_fallback_hits);
            if (stats.dflash2_hits > 0 && stats.dflash2_draft_ms > 0.0) {
                printf("dflash2_avg_draft_ms: %.4f\n", stats.dflash2_draft_ms / (double)stats.dflash2_hits);
            }
        }
        printf("peak_gpu_gb: %.3f\n", stats.peak_gpu_gb);
        if (batch_size > 1u) {
            for (uint32_t s = 0; s < batch_outputs.size(); ++s) {
                printf("session_%u_token_ids:", s);
                for (int32_t id : batch_outputs[s]) printf(" %d", id);
                printf("\n");
            }
        } else {
            printf("generated_token_ids:");
            for (int32_t id : output_tokens) printf(" %d", id);
            printf("\n");
        }
    } else if (bench_json_path.empty()) {
        if (batch_size > 1u) {
            for (uint32_t s = 0; s < batch_outputs.size(); ++s) {
                printf("session %u: %s\n", s, qwen4_format_token_ids(batch_outputs[s]).c_str());
            }
        } else {
            printf("%s\n", qwen4_format_token_ids(output_tokens).c_str());
        }
    }

    qwen4_engine_free(eng);
    return 0;
}
