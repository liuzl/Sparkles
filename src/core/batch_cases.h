#pragma once
/*
 * Shared, zero-dependency `--batch-cases <path.json>` manifest parser and
 * structured summary writer for Sparkles standalone engine CLIs
 * (`qwen4_engine`, `inkling2_engine`, `m5_engine`).
 *
 * Pure C++17 host header built strictly on `src/sparkles_json.h`.
 */

#include "sparkles_json.h"

#include <stdint.h>
#include <stdio.h>
#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace sparkles {

struct BatchCaseSpec {
    std::string          name;
    std::vector<int32_t> token_ids;
    bool                 has_token_ids = false;
    std::string          prompt;
    bool                 has_prompt = false;
    bool                 has_raw_prompt = false;
    bool                 raw_prompt = false;

    bool                 has_max_tokens = false;
    uint32_t             max_tokens = 64u;
    bool                 has_greedy = false;
    bool                 greedy = true;
    bool                 has_temp = false;
    float                temp = 0.0f;
    bool                 has_top_p = false;
    float                top_p = 1.0f;
    bool                 has_top_k = false;
    uint32_t             top_k = 0u;
    bool                 has_min_p = false;
    float                min_p = 0.0f;
    bool                 has_presence_penalty = false;
    float                presence_penalty = 0.0f;
    bool                 has_seed = false;
    uint64_t             seed = 42ull;
    bool                 has_logprobs_top_k = false;
    uint32_t             logprobs_top_k = 20u;

    std::string          dump_logprobs;
    std::string          dump_tokens;
    bool                 prefill_only = false;

    /* Runtime-toggleable speculation overrides */
    bool                 has_no_mtp = false;
    bool                 no_mtp = false;
    bool                 has_mtp_depth = false;
    int32_t              mtp_depth = -1; /* -1 => inherit CLI default */
    bool                 has_no_dflash = false;
    bool                 no_dflash = false;
    bool                 has_no_dspark = false;
    bool                 no_dspark = false;
    bool                 has_no_suffix = false;
    bool                 no_suffix = false;
};

struct BatchCasesManifest {
    std::string                summary_out;
    std::vector<BatchCaseSpec> cases;
};

struct BatchCaseResult {
    std::string          name;
    uint32_t             prompt_tokens = 0u;
    uint32_t             gen_tokens = 0u;
    double               prefill_ms = 0.0;
    double               prefill_tok_s = 0.0;
    double               decode_ms = 0.0;
    double               decode_tok_s = 0.0;
    double               wall_ms = 0.0;
    std::vector<int32_t> tokens;
};

static inline bool load_batch_cases_manifest(
    const std::string& path,
    BatchCasesManifest& out,
    std::string* err = nullptr)
{
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };

    out = BatchCasesManifest{};
    std::ifstream ifs(path);
    if (!ifs) {
        return fail("Failed to open --batch-cases manifest: " + path);
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string content = ss.str();

    JsonValue root;
    std::string perr;
    if (!JsonParser::parse(content, root, &perr)) {
        return fail("Invalid JSON in --batch-cases manifest '" + path + "': " + perr);
    }

    const JsonValue* cases_val = nullptr;
    if (root.is_object()) {
        if (const JsonValue* so = root.get("summary_out")) {
            if (!so->is_null()) {
                if (!so->is_string()) {
                    return fail("Field 'summary_out' must be a string");
                }
                out.summary_out = so->sval;
            }
        }
        cases_val = root.get("cases");
        if (!cases_val || !cases_val->is_array()) {
            return fail("Manifest object must contain a 'cases' array");
        }
    } else if (root.is_array()) {
        cases_val = &root;
    } else {
        return fail("Manifest root must be a JSON object or array");
    }

    if (cases_val->arr.empty()) {
        return fail("Manifest 'cases' array must not be empty");
    }

    out.cases.reserve(cases_val->arr.size());
    for (size_t idx = 0u; idx < cases_val->arr.size(); ++idx) {
        const JsonValue& obj = cases_val->arr[idx];
        if (!obj.is_object()) {
            return fail("cases[" + std::to_string(idx) + "] must be a JSON object");
        }
        BatchCaseSpec c{};
        c.name = "case_" + std::to_string(idx);
        if (const JsonValue* nv = obj.get("name")) {
            if (!nv->is_null()) {
                if (!nv->is_string()) {
                    return fail("cases[" + std::to_string(idx) + "].name must be a string");
                }
                if (!nv->sval.empty()) c.name = nv->sval;
            }
        }

        if (const JsonValue* tv = obj.get("token_ids")) {
            if (!tv->is_null()) {
                if (!tv->is_array() || tv->arr.empty()) {
                    return fail("cases[" + std::to_string(idx) + "].token_ids must be a non-empty integer array");
                }
                c.token_ids.reserve(tv->arr.size());
                for (size_t ti = 0u; ti < tv->arr.size(); ++ti) {
                    int64_t tid = 0;
                    if (!tv->arr[ti].try_int64(tid)) {
                        return fail("cases[" + std::to_string(idx) + "].token_ids[" + std::to_string(ti) + "] must be an integer");
                    }
                    c.token_ids.push_back((int32_t)tid);
                }
                c.has_token_ids = true;
            }
        }

        if (const JsonValue* pv = obj.get("prompt")) {
            if (!pv->is_null()) {
                if (!pv->is_string()) {
                    return fail("cases[" + std::to_string(idx) + "].prompt must be a string");
                }
                c.prompt = pv->sval;
                c.has_prompt = true;
            }
        }

        if (!c.has_token_ids && !c.has_prompt) {
            return fail("cases[" + std::to_string(idx) + "] ('" + c.name + "') must specify 'token_ids' or 'prompt'");
        }

        if (const JsonValue* v = obj.get("raw_prompt")) {
            if (!v->is_null()) {
                if (!v->is_bool()) return fail("cases[" + std::to_string(idx) + "].raw_prompt must be a bool");
                c.has_raw_prompt = true;
                c.raw_prompt = v->bval;
            }
        }

        if (const JsonValue* v = obj.get("max_tokens")) {
            if (!v->is_null()) {
                int64_t iv = 0;
                if (!v->try_int64(iv) || iv < 0) {
                    return fail("cases[" + std::to_string(idx) + "].max_tokens must be a non-negative integer");
                }
                c.has_max_tokens = true;
                c.max_tokens = (uint32_t)iv;
            }
        }

        if (const JsonValue* v = obj.get("greedy")) {
            if (!v->is_null()) {
                if (!v->is_bool()) return fail("cases[" + std::to_string(idx) + "].greedy must be a bool");
                c.has_greedy = true;
                c.greedy = v->bval;
            }
        }

        const JsonValue* temp_v = obj.get("temp");
        if (!temp_v || temp_v->is_null()) temp_v = obj.get("temperature");
        if (temp_v && !temp_v->is_null()) {
            double dv = 0.0;
            if (!temp_v->try_double(dv) || dv < 0.0) {
                return fail("cases[" + std::to_string(idx) + "].temp must be a non-negative number");
            }
            c.has_temp = true;
            c.temp = (float)dv;
        }

        if (const JsonValue* v = obj.get("top_p")) {
            if (!v->is_null()) {
                double dv = 0.0;
                if (!v->try_double(dv)) return fail("cases[" + std::to_string(idx) + "].top_p must be a number");
                c.has_top_p = true;
                c.top_p = (float)dv;
            }
        }

        if (const JsonValue* v = obj.get("top_k")) {
            if (!v->is_null()) {
                int64_t iv = 0;
                if (!v->try_int64(iv) || iv < 0) {
                    return fail("cases[" + std::to_string(idx) + "].top_k must be a non-negative integer");
                }
                c.has_top_k = true;
                c.top_k = (uint32_t)iv;
            }
        }

        if (const JsonValue* v = obj.get("min_p")) {
            if (!v->is_null()) {
                double dv = 0.0;
                if (!v->try_double(dv)) return fail("cases[" + std::to_string(idx) + "].min_p must be a number");
                c.has_min_p = true;
                c.min_p = (float)dv;
            }
        }

        if (const JsonValue* v = obj.get("presence_penalty")) {
            if (!v->is_null()) {
                double dv = 0.0;
                if (!v->try_double(dv)) {
                    return fail("cases[" + std::to_string(idx) + "].presence_penalty must be a number");
                }
                c.has_presence_penalty = true;
                c.presence_penalty = (float)dv;
            }
        }

        if (const JsonValue* v = obj.get("seed")) {
            if (!v->is_null()) {
                uint64_t uv = 0ull;
                int64_t iv = 0;
                if (v->try_uint64(uv)) {
                    c.has_seed = true;
                    c.seed = uv;
                } else if (v->try_int64(iv)) {
                    c.has_seed = true;
                    c.seed = (uint64_t)iv;
                } else {
                    return fail("cases[" + std::to_string(idx) + "].seed must be an integer");
                }
            }
        }

        if (const JsonValue* v = obj.get("logprobs_top_k")) {
            if (!v->is_null()) {
                int64_t iv = 0;
                if (!v->try_int64(iv)) {
                    return fail("cases[" + std::to_string(idx) + "].logprobs_top_k must be an integer");
                }
                if (iv < 1) iv = 1;
                if (iv > 64) iv = 64;
                c.has_logprobs_top_k = true;
                c.logprobs_top_k = (uint32_t)iv;
            }
        }

        if (const JsonValue* v = obj.get("dump_logprobs")) {
            if (!v->is_null()) {
                if (!v->is_string()) return fail("cases[" + std::to_string(idx) + "].dump_logprobs must be a string");
                c.dump_logprobs = v->sval;
            }
        }

        if (const JsonValue* v = obj.get("dump_tokens")) {
            if (!v->is_null()) {
                if (!v->is_string()) return fail("cases[" + std::to_string(idx) + "].dump_tokens must be a string");
                c.dump_tokens = v->sval;
            }
        }

        if (const JsonValue* v = obj.get("prefill_only")) {
            if (!v->is_null()) {
                if (!v->is_bool()) return fail("cases[" + std::to_string(idx) + "].prefill_only must be a bool");
                c.prefill_only = v->bval;
            }
        }

        if (const JsonValue* v = obj.get("no_mtp")) {
            if (!v->is_null()) {
                if (!v->is_bool()) return fail("cases[" + std::to_string(idx) + "].no_mtp must be a bool");
                c.has_no_mtp = true;
                c.no_mtp = v->bval;
            }
        }

        if (const JsonValue* v = obj.get("mtp_depth")) {
            if (!v->is_null()) {
                int64_t iv = -1;
                if (!v->try_int64(iv) || iv < -1) {
                    return fail("cases[" + std::to_string(idx) + "].mtp_depth must be an integer >= -1");
                }
                c.has_mtp_depth = true;
                c.mtp_depth = (int32_t)iv;
            }
        }

        const JsonValue* ndf_v = obj.get("no_dflash");
        if (!ndf_v || ndf_v->is_null()) ndf_v = obj.get("no_dflash2");
        if (ndf_v && !ndf_v->is_null()) {
            if (!ndf_v->is_bool()) return fail("cases[" + std::to_string(idx) + "].no_dflash must be a bool");
            c.has_no_dflash = true;
            c.no_dflash = ndf_v->bval;
        }

        if (const JsonValue* v = obj.get("no_dspark")) {
            if (!v->is_null()) {
                if (!v->is_bool()) return fail("cases[" + std::to_string(idx) + "].no_dspark must be a bool");
                c.has_no_dspark = true;
                c.no_dspark = v->bval;
            }
        }

        const JsonValue* nsuf_v = obj.get("no_suffix");
        if (!nsuf_v || nsuf_v->is_null()) nsuf_v = obj.get("no_suffix_spec");
        if (nsuf_v && !nsuf_v->is_null()) {
            if (!nsuf_v->is_bool()) return fail("cases[" + std::to_string(idx) + "].no_suffix must be a bool");
            c.has_no_suffix = true;
            c.no_suffix = nsuf_v->bval;
        }

        out.cases.push_back(std::move(c));
    }

    return true;
}

static inline bool write_batch_cases_summary_json(
    const std::string& path,
    const char* arch,
    double load_s,
    const std::vector<BatchCaseResult>& results)
{
    FILE* fp = fopen(path.c_str(), "w");
    if (!fp) return false;
    fprintf(fp, "{\n");
    fprintf(fp, "  \"arch\": %s,\n", json_escape(arch ? arch : "").c_str());
    fprintf(fp, "  \"load_s\": %.6f,\n", load_s);
    fprintf(fp, "  \"cases\": [\n");
    for (size_t i = 0u; i < results.size(); ++i) {
        const BatchCaseResult& r = results[i];
        fprintf(fp, "    {\n");
        fprintf(fp, "      \"name\": %s,\n", json_escape(r.name).c_str());
        fprintf(fp, "      \"prompt_tokens\": %u,\n", r.prompt_tokens);
        fprintf(fp, "      \"gen_tokens\": %u,\n", r.gen_tokens);
        fprintf(fp, "      \"prefill_ms\": %.3f,\n", r.prefill_ms);
        fprintf(fp, "      \"prefill_tok_s\": %.3f,\n", r.prefill_tok_s);
        fprintf(fp, "      \"decode_ms\": %.3f,\n", r.decode_ms);
        fprintf(fp, "      \"decode_tok_s\": %.3f,\n", r.decode_tok_s);
        fprintf(fp, "      \"wall_ms\": %.3f,\n", r.wall_ms);
        fprintf(fp, "      \"tokens\": [");
        for (size_t j = 0u; j < r.tokens.size(); ++j) {
            fprintf(fp, "%s%d", j ? ", " : "", r.tokens[j]);
        }
        fprintf(fp, "]\n");
        fprintf(fp, "    }%s\n", (i + 1u < results.size()) ? "," : "");
    }
    fprintf(fp, "  ]\n");
    fprintf(fp, "}\n");
    const bool ok = (ferror(fp) == 0);
    fclose(fp);
    return ok;
}

} /* namespace sparkles */
