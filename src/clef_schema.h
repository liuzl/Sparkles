#pragma once
#include "sparkles_json.h"
#include "clef_head.h"
#include "core/sparkles_image.h"
#include <algorithm>
#include <cmath>
#include <charconv>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace joint {
using sparkles::json_escape;
using sparkles::JsonValue;
using std::string;
constexpr size_t text_limit = 1u << 20;
constexpr size_t body_limit = 2u << 20;
struct TooLarge {};
constexpr char model[] = "clef-2-q4gb10";
constexpr char workers_model[] = "clef-2";
inline bool is_model(const string& name) { return name == model || name == workers_model; }

inline void check(bool ok) {
    if (!ok)
        throw std::invalid_argument("invalid Clef schema or context");
}

inline string canonical(const JsonValue& v) {
    // Match Python json.dumps after parsing. Preserve arbitrary-precision
    // integers and keep this normalization local to the decision prompt.
    if (v.is_number() && v.num_raw.find_first_of(".eE") != string::npos) {
        const double mag = std::abs(v.nval);
        const bool scientific = mag >= 1e16 || (mag > 0 && mag < 1e-4);
        char buf[48];
        auto result = std::to_chars(buf, buf + sizeof buf, v.nval,
                                    scientific ? std::chars_format::scientific : std::chars_format::fixed);
        check(result.ec == std::errc{});
        string value(buf, result.ptr);
        if (!scientific && value.find('.') == string::npos)
            value += ".0";
        return value;
    }
    if (!v.is_object() && !v.is_array())
        return v.to_json();
    string s = v.is_object() ? "{" : "[";
    for (auto& kv : v.obj) {
        if (s.size() > 1)
            s += ",";
        s += json_escape(kv.first) + ":" + canonical(kv.second);
    }
    for (auto& item : v.arr) {
        if (s.size() > 1)
            s += ",";
        s += canonical(item);
    }
    return s + (v.is_object() ? "}" : "]");
}

struct Field {
    string name, kind, legend;
    std::vector<string> keys, tie_order;
};

struct Input {
    std::vector<int> ids, meta;
    std::vector<float> scores;
    std::vector<Field> fields;

    std::vector<sparkles::ImageSpanPayload> media;
    string model_name = model;

    void prepare(const string& body, Head& head) {
        JsonValue req;
        bool valid = body.size() <= body_limit && sparkles::JsonParser::parse(body, req, nullptr, true);
        auto images = valid ? req.get("images") : nullptr;
        if (body.size() > body_limit || (!images && body.size() > text_limit))
            throw TooLarge{};
        check(valid);
        auto state = req.get("state"), qs = req.get("questions");
        model_name = req.str_or("model", "");
        check(req.obj.size() == (images ? 4u : 3u) && is_model(model_name) && state &&
              (state->is_string() || state->is_object() || state->is_array()) && qs && qs->is_object() &&
              !qs->obj.empty() && qs->obj.size() <= 64);
        auto render = [](const JsonValue& v) { return v.is_string() ? v.sval : canonical(v); };
        ids.resize(context);
        int n = 0;
        auto push = [&](const string& s, bool span = false) {
            int count = head.encode(s.data(), s.size(), ids.data() + n, context - n);
            check(count >= 0 && count <= context - n);
            if (span) {
                check(count > 0);
                meta.push_back(n);
                meta.push_back(n + count);
            }
            n += count;
        };
        meta = {0, int(qs->obj.size())};
        push("<|im_start|>system\nRead the complete state and schema. Decide every field jointly. "
             "Each answer must be exactly one of that field's allowed "
             "options.<|im_end|>\n<|im_start|>user\nSTATE:\n");
        if (images) {
            check(images->is_array() && images->arr.size() <= 32);
            size_t text_bytes = body.size();
            for (const auto& item : images->arr) {
                check(item.is_string() && item.sval.size() <= text_bytes);
                text_bytes -= item.sval.size();
            }
            if (text_bytes > text_limit)
                throw TooLarge{};
            size_t remaining = 4096;
            for (const auto& item : images->arr) {
                check(head.vision() && remaining);
                std::vector<uint8_t> bytes;
                string mime, err;
                auto& image = media.emplace_back();
                check(sparkles::parse_image_data_uri(item.sval, bytes, mime, body_limit, err) &&
                      head.prepare_image(bytes, image));
                push("<|vision_start|>");
                const size_t count = image.meta.tok_len;
                check(n > 0 && ids[n - 1] == 248053 && count && count <= 2048 &&
                      count <= remaining && count <= size_t(context - n));
                remaining -= count;
                image.meta.tok_offset = n;
                std::fill_n(ids.data() + n, count, 248056);
                n += count;
                push("<|vision_end|>");
            }
            // The release processor emits one newline after the whole media prefix.
            if (!media.empty())
                push("\n");
        }
        push(render(*state));
        push("\n\nSCHEMA FIELDS:\n");
        for (auto& name : qs->obj_keys) {
            auto& q = *qs->get(name);
            check(!name.empty() && q.is_object());
            for (auto& k : q.obj_keys)
                check(k == "type" || k == "instructions" || k == "criteria");
            auto& f = fields.emplace_back();
            f.name = name;
            f.kind = q.str_or("type", "");
            auto c = q.get("criteria"), ins = q.get("instructions");
            check(!ins || ins->is_null() || ins->is_string() || ins->is_object() || ins->is_array());
            if (f.kind == "noul") {
                check(!c || c->is_object() || c->is_null());
                if (c)
                    for (auto& k : c->obj_keys)
                        check(k == "true" || k == "false");
                f.keys = {"true", "false"};
                meta.push_back(0);
            } else if (f.kind == "choice") {
                check(c && c->is_object() && !c->get(""));
                f.tie_order = c->obj_keys;
                for (auto& kv : c->obj)
                    f.keys.push_back(kv.first);
                meta.push_back(1);
            } else {
                check(f.kind == "score" && c && c->is_array() && c->arr.size() <= 255);
                f.legend = "{";
                for (size_t i = 0; i < c->arr.size(); i++) {
                    f.keys.push_back(std::to_string(i));
                    if (i)
                        f.legend += ",";
                    f.legend += json_escape(f.keys.back()) + ":" + c->arr[i].to_json();
                }
                f.legend += "}";
                meta.push_back(2);
            }
            check(f.keys.size() >= 2 && f.keys.size() <= 255);
            push("\nFIELD " + std::to_string(fields.size()) + "\nID: " + name + "\nTYPE: " + f.kind +
                 "\nINSTRUCTION: ");
            push(!ins || ins->is_null() || (ins->is_string() && ins->sval.empty()) ? name : render(*ins),
                 true);
            push("\nALLOWED OPTIONS:\n");
            meta.push_back(int(f.keys.size()));
            for (size_t j = 0; j < f.keys.size(); j++) {
                const string& key = f.keys[j];
                push("OPTION " + std::to_string(j + 1) + ": ");
                auto desc = !c ? nullptr : c->is_array() ? &c->arr[j] : c->get(key);
                string s = "{";
                if (!desc && f.kind == "noul")
                    s += "\"description\":" +
                         json_escape(j ? "The proposition is false or the answer is no."
                                       : "The proposition is true or the answer is yes.") +
                         ",";
                else if (desc && !desc->is_null())
                    s += "\"description\":" + canonical(*desc) + ",";
                push(s + "\"option_id\":" + json_escape(key) + "}", true);
                push("\n");
                scores.push_back(NAN);
            }
            push("END FIELD\n");
        }
        push("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:");
        ids.resize(n);
        meta[0] = n;
    }

    string response() const {
        std::ostringstream out;
        out << "{\"model\":" << json_escape(model_name) << ",\"answers\":{";
        size_t offset = 0;
        auto rounded = [](double v) { return std::nearbyint(v * 10000.) / 10000.; };
        out.precision(12);
        for (const auto& f : fields) {
            if (offset)
                out << ",";
            auto first = scores.begin() + offset;
            auto best = *std::max_element(first, first + f.keys.size());
            std::map<string, double> p;
            double sum = 0, expected = 0, squares = 0;
            for (auto& k : f.keys) {
                double v = scores.at(offset++);
                if (!std::isfinite(v))
                    throw std::runtime_error("invalid logits");
                sum += (p[k] = std::exp(v - best));
                squares += p[k] * p[k];
            }
            out << json_escape(f.name) << ":{\"type\":" << json_escape(f.kind);
            if (f.kind == "noul")
                out << ",\"noul\":" << rounded(p.at("true") / sum);
            else {
                // The release uses max probability. The opt-in Workers alias
                // estimates its observed normalized concentration before rounding.
                const double k = f.keys.size();
                const double confidence = model_name == workers_model
                    ? std::clamp((k * squares / (sum * sum) - 1.) / (k - 1.), 0., 1.)
                    : 1. / sum;
                out << ",\"confidence\":" << rounded(confidence) << ",\"probabilities\":{";
                for (size_t i = 0; i < f.keys.size(); i++) {
                    auto& k = f.keys[i];
                    if (i)
                        out << ",";
                    expected += i * p.at(k) / sum;
                    out << json_escape(k) << ":" << rounded(p.at(k) / sum);
                }
                out << "}";
                if (f.kind == "score")
                    out << ",\"score\":" << rounded(expected) << ",\"legend\":" << f.legend;
                else
                    for (auto& k : f.tie_order)
                        if (p.at(k) == 1.) {
                            out << ",\"choice\":" << json_escape(k);
                            break;
                        }
            }
            out << "}";
        }
        out << "},\"usage\":{\"input_tokens\":" << ids.size() << ",\"output_tokens\":0}}";
        return out.str();
    }
};
} // namespace joint
