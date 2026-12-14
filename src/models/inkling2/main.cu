/*
 * Standalone CLI binary (build/inkling2_engine) for thinkingmachines/Inkling-2-Mini
 * supporting quality oracle logit dumps, layer checkpoints, solo benchmarks, and needles.
 */

#include "inkling2_config.h"
#include "inkling2_tokenizer.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<int32_t> read_ids_file(const std::string& path) {
    std::vector<int32_t> ids;
    std::ifstream ifs(path);
    int32_t v = 0;
    while (ifs >> v) ids.push_back(v);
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
    std::string ids_file;
    std::string eval_pos_csv;
    std::string dump_logits_path;
    std::string bench_json_path;
    uint32_t max_tokens = 32u;
    uint32_t max_ctx = 16384u;
    uint32_t prefill_chunk = 1024u;
    bool greedy = true;
    float temperature = 0.0f;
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
        else if (a == "--token-ids-file" && need_arg(ids_file)) {}
        else if (a == "--eval-positions" && need_arg(eval_pos_csv)) {}
        else if (a == "--dump-logits" && need_arg(dump_logits_path)) {}
        else if (a == "--bench-json" && need_arg(bench_json_path)) {}
        else if (a == "--max-tokens" && need_arg(val)) max_tokens = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--max-ctx" && need_arg(val)) max_ctx = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--prefill-chunk" && need_arg(val)) prefill_chunk = (uint32_t)std::strtoul(val.c_str(), nullptr, 10);
        else if (a == "--greedy") { greedy = true; temperature = 0.0f; }
        else if (a == "--temperature" && need_arg(val)) {
            temperature = std::strtof(val.c_str(), nullptr);
            greedy = (temperature <= 0.0f);
        }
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
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    if (ids_file.empty()) {
        std::fprintf(stderr, "Usage: inkling2_engine --model <dir> --token-ids-file <file> [--max-tokens N]\n");
        return 2;
    }

    std::vector<int32_t> prompt = read_ids_file(ids_file);
    if (prompt.empty()) {
        std::fprintf(stderr, "Empty token-ids-file: %s\n", ids_file.c_str());
        return 2;
    }

    if (prompt.size() + max_tokens + 64u > max_ctx) {
        max_ctx = (uint32_t)(prompt.size() + max_tokens + 64u);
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
