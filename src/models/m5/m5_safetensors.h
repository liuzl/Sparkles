#pragma once
/*
 * Pure C++17 Sharded HuggingFace Safetensors Reader for Mistral 5.
 *
 * Supports:
 *   - Single `model.safetensors` or sharded `model.safetensors.index.json`
 *   - Direct POSIX mmap() with zero copy on host
 *   - Automatic prefix resolution: checks both `model.language_model.<name>` (VLM)
 *     and `model.<name>` (text-only CausalLM) seamlessly
 *   - Dtype tags: BF16, F32, F16, F8_E4M3, U8 (MXFP8/MXFP4/NVFP4 packed weights & scales)
 */

#include "sparkles_json.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace sparkles {
namespace m5 {

enum class StDtype : uint8_t {
    UNKNOWN = 0u,
    BF16    = 1u,
    F32     = 2u,
    F16     = 3u,
    F8_E4M3 = 4u,
    U8      = 5u,
    I32     = 6u
};

struct StTensorInfo {
    std::string          name;
    StDtype              dtype      = StDtype::UNKNOWN;
    std::vector<int64_t> shape;
    uint32_t             shard_idx  = 0u;
    size_t               data_off   = 0u; /* Absolute byte offset inside mmap'd shard */
    size_t               nbytes     = 0u;

    size_t numel() const {
        size_t n = 1u;
        for (int64_t d : shape) n *= (size_t)d;
        return n;
    }
};

struct StShard {
    std::string path;
    int         fd   = -1;
    void*       base = nullptr;
    size_t      size = 0u;
};

class M5SafetensorsReader {
public:
    M5SafetensorsReader() = default;
    ~M5SafetensorsReader() { close(); }

    M5SafetensorsReader(const M5SafetensorsReader&)            = delete;
    M5SafetensorsReader& operator=(const M5SafetensorsReader&) = delete;

    void close() {
        const bool keep_cache = keep_page_cache_enabled();
        for (auto& s : shards_) {
            if (s.base && s.base != MAP_FAILED) {
#if defined(MADV_DONTNEED)
                if (!keep_cache && s.size > 0u) {
                    (void)::madvise(s.base, s.size, MADV_DONTNEED);
                }
#endif
                ::munmap(s.base, s.size);
            }
            if (s.fd >= 0) {
#if defined(POSIX_FADV_DONTNEED)
                if (!keep_cache) {
                    (void)::posix_fadvise(s.fd, 0, 0, POSIX_FADV_DONTNEED);
                }
#endif
                ::close(s.fd);
            }
            s.base = nullptr;
            s.fd   = -1;
        }
        shards_.clear();
        tensors_.clear();
    }

    bool open(const std::string& model_dir, std::string& err) {
        close();
        std::vector<std::string> shard_paths;

        auto load_index = [&](const std::string& idx_path) -> bool {
            std::ifstream f(idx_path, std::ios::in | std::ios::binary);
            if (!f) { err = "cannot open " + idx_path; return false; }
            std::ostringstream ss;
            ss << f.rdbuf();
            const std::string raw = ss.str();
            StJsonCursor cur{raw.data(), raw.size(), 0u};
            if (!cur.consume('{')) { err = "invalid index json in " + idx_path; return false; }
            std::unordered_map<std::string, bool> seen;
            bool found_wm = false;
            while (cur.p < cur.n) {
                cur.ws();
                if (cur.consume('}')) break;
                std::string k;
                if (!cur.parse_string(k) || !cur.consume(':')) {
                    err = "invalid index json key in " + idx_path;
                    return false;
                }
                if (k == "weight_map") {
                    found_wm = true;
                    if (!cur.consume('{')) { err = "invalid weight_map in " + idx_path; return false; }
                    while (cur.p < cur.n) {
                        cur.ws();
                        if (cur.consume('}')) break;
                        std::string tname, fname;
                        if (!cur.parse_string(tname) || !cur.consume(':') || !cur.parse_string(fname)) {
                            err = "invalid weight_map entry in " + idx_path;
                            return false;
                        }
                        if (!seen[fname]) {
                            seen[fname] = true;
                            shard_paths.push_back(model_dir + "/" + fname);
                        }
                        cur.consume(',');
                    }
                } else {
                    if (!cur.skip_value()) { err = "invalid index json value in " + idx_path; return false; }
                }
                cur.consume(',');
            }
            if (!found_wm || shard_paths.empty()) {
                err = "missing weight_map in " + idx_path;
                return false;
            }
            return true;
        };

        auto is_reg = [](const std::string& p) {
            struct stat st{};
            return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
        };

        const std::string hf_idx      = model_dir + "/model.safetensors.index.json";
        const std::string mistral_idx = model_dir + "/consolidated.safetensors.index.json";
        const std::string hf_single   = model_dir + "/model.safetensors";
        const std::string ms_single   = model_dir + "/consolidated.safetensors";

        if (is_reg(hf_idx)) {
            if (!load_index(hf_idx)) return false;
        } else if (is_reg(mistral_idx)) {
            if (!load_index(mistral_idx)) return false;
        } else if (is_reg(hf_single)) {
            shard_paths.push_back(hf_single);
        } else if (is_reg(ms_single)) {
            shard_paths.push_back(ms_single);
        } else {
            /* Scan for sharded Mistral-native consolidated-*.safetensors or model-*.safetensors */
            DIR* dp = ::opendir(model_dir.c_str());
            if (dp) {
                struct dirent* de = nullptr;
                while ((de = ::readdir(dp)) != nullptr) {
                    const std::string name(de->d_name);
                    if (name.size() > 12u &&
                        name.substr(name.size() - 12u) == ".safetensors" &&
                        (name.rfind("consolidated", 0u) == 0u || name.rfind("model-", 0u) == 0u)) {
                        shard_paths.push_back(model_dir + "/" + name);
                    }
                }
                ::closedir(dp);
                std::sort(shard_paths.begin(), shard_paths.end());
            }
            if (shard_paths.empty()) {
                err = "no model.safetensors / consolidated.safetensors (or index) in " + model_dir;
                return false;
            }
        }

        for (const std::string& sp : shard_paths) {
            if (!add_shard(sp, err)) {
                close();
                return false;
            }
        }
        return !tensors_.empty();
    }

    const StTensorInfo* find_exact(const std::string& name) const {
        auto it = tensors_.find(name);
        return (it != tensors_.end()) ? &it->second : nullptr;
    }

    /* Lookup with Mistral-native exact match first (avoids 3x HF-prefix hash misses on
     * 59k+ Mistral-native tensors), followed by VLM (`model.language_model.*`), CausalLM
     * (`model.*`), and special alias fallbacks (`tok_embeddings.weight`, `output.weight`). */
    const StTensorInfo* find_lm(const std::string& suffix) const {
        if (const StTensorInfo* t = find_exact(suffix)) return t;
        if (const StTensorInfo* t = find_exact("model.language_model." + suffix)) return t;
        if (const StTensorInfo* t = find_exact("model." + suffix)) return t;
        if (const StTensorInfo* t = find_exact("language_model.model." + suffix)) return t;
        if (suffix == "embed_tokens.weight") {
            if (const StTensorInfo* t = find_exact("mm_embeddings.tok_embeddings.weight")) return t;
            if (const StTensorInfo* t = find_exact("tok_embeddings.weight")) return t;
        } else if (suffix == "lm_head.weight") {
            if (const StTensorInfo* t = find_exact("output.weight")) return t;
        } else if (suffix == "residual_readout.logit") {
            if (const StTensorInfo* t = find_exact("wide_residual_readout.read_logit")) return t;
        }
        return nullptr;
    }

    /* Lookup for vision tower & multimodal projector tensors (HF & Mistral-native prefixes). */
    const StTensorInfo* find_vision(const std::string& suffix) const {
        if (const StTensorInfo* t = find_exact("model." + suffix)) return t;
        if (const StTensorInfo* t = find_exact(suffix)) return t;
        static constexpr const char* kVt = "vision_tower.";
        static constexpr const char* kMp = "multi_modal_projector.";
        if (suffix.rfind(kVt, 0u) == 0u) {
            const std::string rest = suffix.substr(std::strlen(kVt));
            if (const StTensorInfo* t = find_exact("mm_embeddings.vision_encoder." + rest)) return t;
            if (const StTensorInfo* t = find_exact("vision_encoder." + rest)) return t;
            if (const StTensorInfo* t = find_exact("model.vision_encoder." + rest)) return t;
        } else if (suffix.rfind(kMp, 0u) == 0u) {
            const std::string rest = suffix.substr(std::strlen(kMp));
            if (const StTensorInfo* t = find_exact("mm_embeddings." + rest)) return t;
            if (const StTensorInfo* t = find_exact("vision_language_adapter." + rest)) return t;
            if (const StTensorInfo* t = find_exact("model.vision_language_adapter." + rest)) return t;
            // Bare norm.weight belongs to the language model.
            if (rest != "norm.weight") return find_exact(rest);
        }
        return nullptr;
    }

    const uint8_t* data_ptr(const StTensorInfo* info) const {
        if (!info || info->shard_idx >= shards_.size()) return nullptr;
        return static_cast<const uint8_t*>(shards_[info->shard_idx].base) + info->data_off;
    }

    int shard_fd(uint32_t shard_idx) const {
        return (shard_idx < shards_.size()) ? shards_[shard_idx].fd : -1;
    }

    size_t shard_size(uint32_t shard_idx) const {
        return (shard_idx < shards_.size()) ? shards_[shard_idx].size : 0u;
    }

    bool has_tensor_suffix(const std::string& sfx) const {
        for (const auto& kv : tensors_) {
            const std::string& k = kv.first;
            if (k.size() >= sfx.size() &&
                k.compare(k.size() - sfx.size(), sfx.size(), sfx) == 0) {
                return true;
            }
        }
        return false;
    }

    static bool keep_page_cache_enabled() {
        static const bool keep = []() {
            const char* env = std::getenv("SPARKLES_M5_KEEP_PAGE_CACHE");
            return env && env[0] == '1';
        }();
        return keep;
    }

    /* Evict completely-read full pages strictly inside [file_offset, file_offset + nbytes)
     * from Linux page cache so UMA systems (e.g. GB10 119.6 GiB) never double-reside
     * 55+ GiB of clean file cache alongside 55+ GiB of pinned GPU weights during load. */
    void evict_page_cache_range(uint32_t shard_idx, size_t file_offset, size_t nbytes) const {
#if defined(POSIX_FADV_DONTNEED)
        if (keep_page_cache_enabled() || shard_idx >= shards_.size() || nbytes < 65536u) return;
        const StShard& s = shards_[shard_idx];
        if (s.fd < 0) return;
        static const size_t kPageSize = []() -> size_t {
            long ps = ::sysconf(_SC_PAGESIZE);
            return (ps > 0) ? static_cast<size_t>(ps) : 4096u;
        }();
        const size_t start = (file_offset + kPageSize - 1u) & ~(kPageSize - 1u);
        const size_t end   = (file_offset + nbytes) & ~(kPageSize - 1u);
        if (end > start) {
            (void)::posix_fadvise(s.fd, static_cast<off_t>(start),
                                  static_cast<off_t>(end - start), POSIX_FADV_DONTNEED);
        }
#else
        (void)shard_idx;
        (void)file_offset;
        (void)nbytes;
#endif
    }

    /* Thread-safe exact POSIX pread() loop (handles EINTR & short reads without mmap faults). */
    bool pread_exact(uint32_t shard_idx, size_t file_offset, void* dst, size_t nbytes) const {
        if (shard_idx >= shards_.size()) return false;
        const StShard& s = shards_[shard_idx];
        if (s.fd < 0 || file_offset > s.size || nbytes > s.size - file_offset) return false;
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t rem = nbytes;
        size_t off = file_offset;
        while (rem > 0u) {
            const ssize_t r = ::pread(s.fd, p, rem, static_cast<off_t>(off));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            p   += static_cast<size_t>(r);
            off += static_cast<size_t>(r);
            rem -= static_cast<size_t>(r);
        }
        evict_page_cache_range(shard_idx, file_offset, nbytes);
        return true;
    }

    /* Streaming slice reader: convert [elem_offset, elem_offset + elem_count) directly from mmap to FP32. */
    bool read_slice_as_f32(const StTensorInfo* info, size_t elem_offset, size_t elem_count,
                           std::vector<float>& out) const {
        if (!info) return false;
        const uint8_t* raw = data_ptr(info);
        if (!raw || elem_offset + elem_count > info->numel()) return false;
        out.resize(elem_count);
        if (info->dtype == StDtype::F32) {
            std::memcpy(out.data(), raw + elem_offset * sizeof(float), elem_count * sizeof(float));
            return true;
        }
        if (info->dtype == StDtype::BF16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw) + elem_offset;
            for (size_t i = 0u; i < elem_count; ++i) {
                const uint32_t bits = (uint32_t)p[i] << 16;
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                out[i] = v;
            }
            return true;
        }
        if (info->dtype == StDtype::F16) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(raw) + elem_offset;
            for (size_t i = 0u; i < elem_count; ++i) {
                const uint16_t h = p[i];
                const uint32_t sign = (uint32_t)(h >> 15) << 31;
                const uint32_t exp  = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits = 0u;
                if (exp == 0u) {
                    if (mant == 0u) {
                        bits = sign;
                    } else {
                        uint32_t m = mant;
                        int e = -14;
                        while ((m & 0x400u) == 0u) { m <<= 1; --e; }
                        m &= 0x3FFu;
                        bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                out[i] = v;
            }
            return true;
        }
        return false;
    }

    /* Convert BF16 / F32 / F16 tensor to host FP32 vector (for small 1D params: norms, logits, A_log, dt_bias). */
    bool read_as_f32(const StTensorInfo* info, std::vector<float>& out) const {
        if (!info) return false;
        return read_slice_as_f32(info, 0u, info->numel(), out);
    }

    /* Streaming slice reader: convert [elem_offset, elem_offset + elem_count) directly from mmap to BF16. */
    bool read_slice_as_bf16_u16(const StTensorInfo* info, size_t elem_offset, size_t elem_count,
                                std::vector<uint16_t>& out) const {
        if (!info) return false;
        const uint8_t* raw = data_ptr(info);
        if (!raw || elem_offset + elem_count > info->numel()) return false;
        out.resize(elem_count);
        if (info->dtype == StDtype::BF16) {
            std::memcpy(out.data(), raw + elem_offset * sizeof(uint16_t), elem_count * sizeof(uint16_t));
            return true;
        }
        std::vector<float> tmp;
        if (!read_slice_as_f32(info, elem_offset, elem_count, tmp)) return false;
        for (size_t i = 0u; i < elem_count; ++i) {
            uint32_t bits = 0u;
            std::memcpy(&bits, &tmp[i], sizeof(float));
            /* Round-to-nearest-even to BF16 */
            const uint32_t lsb = (bits >> 16) & 1u;
            bits += 0x7FFFu + lsb;
            out[i] = (uint16_t)(bits >> 16);
        }
        return true;
    }

    /* Convert BF16 / F32 / F16 tensor to host BF16 (uint16_t) vector. */
    bool read_as_bf16_u16(const StTensorInfo* info, std::vector<uint16_t>& out) const {
        if (!info) return false;
        return read_slice_as_bf16_u16(info, 0u, info->numel(), out);
    }

    size_t num_tensors() const { return tensors_.size(); }
    size_t num_shards()  const { return shards_.size(); }

private:
    static StDtype parse_dtype(const std::string& s) {
        if (s == "BF16")    return StDtype::BF16;
        if (s == "F32")     return StDtype::F32;
        if (s == "F16")     return StDtype::F16;
        if (s == "F8_E4M3") return StDtype::F8_E4M3;
        if (s == "U8")      return StDtype::U8;
        if (s == "I32")     return StDtype::I32;
        return StDtype::UNKNOWN;
    }

    /* Streaming zero-DOM JSON cursor for safetensors headers & index files (supports 100k+ tensors
     * without hitting HTTP JsonParser's MAX_JSON_NODES DoS limit). */
    struct StJsonCursor {
        const char* s = nullptr;
        size_t      n = 0u;
        size_t      p = 0u;

        void ws() {
            while (p < n && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
        }
        bool consume(char ch) {
            ws();
            if (p < n && s[p] == ch) { ++p; return true; }
            return false;
        }
        bool parse_string(std::string& out) {
            ws();
            if (p >= n || s[p] != '"') return false;
            ++p;
            out.clear();
            while (p < n) {
                const char c = s[p++];
                if (c == '"') return true;
                if (c == '\\') {
                    if (p >= n) return false;
                    const char e = s[p++];
                    switch (e) {
                        case '"': case '\\': case '/': out.push_back(e); break;
                        case 'b': out.push_back('\b'); break;
                        case 'f': out.push_back('\f'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        case 'u': {
                            if (p + 4u > n) return false;
                            unsigned cp = 0u;
                            for (int i = 0; i < 4; ++i) {
                                const char h = s[p++];
                                cp <<= 4;
                                if (h >= '0' && h <= '9') cp |= (unsigned)(h - '0');
                                else if (h >= 'a' && h <= 'f') cp |= (unsigned)(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') cp |= (unsigned)(h - 'A' + 10);
                                else return false;
                            }
                            if (cp < 0x80u) out.push_back((char)cp);
                            else if (cp < 0x800u) {
                                out.push_back((char)(0xC0u | (cp >> 6)));
                                out.push_back((char)(0x80u | (cp & 0x3Fu)));
                            } else {
                                out.push_back((char)(0xE0u | (cp >> 12)));
                                out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                                out.push_back((char)(0x80u | (cp & 0x3Fu)));
                            }
                            break;
                        }
                        default: return false;
                    }
                } else {
                    out.push_back(c);
                }
            }
            return false;
        }
        bool parse_int64(int64_t& out) {
            ws();
            if (p >= n) return false;
            bool neg = false;
            if (s[p] == '-') { neg = true; ++p; }
            if (p >= n || s[p] < '0' || s[p] > '9') return false;
            uint64_t v = 0ull;
            while (p < n && s[p] >= '0' && s[p] <= '9') {
                v = v * 10ull + (uint64_t)(s[p++] - '0');
            }
            out = neg ? -(int64_t)v : (int64_t)v;
            return true;
        }
        bool skip_value(int depth = 0) {
            if (depth > 64) return false;
            ws();
            if (p >= n) return false;
            const char c = s[p];
            if (c == '"') {
                std::string dummy;
                return parse_string(dummy);
            }
            if (c == '{') {
                ++p;
                while (p < n) {
                    ws();
                    if (consume('}')) return true;
                    std::string dk;
                    if (!parse_string(dk) || !consume(':') || !skip_value(depth + 1)) return false;
                    consume(',');
                }
                return false;
            }
            if (c == '[') {
                ++p;
                while (p < n) {
                    ws();
                    if (consume(']')) return true;
                    if (!skip_value(depth + 1)) return false;
                    consume(',');
                }
                return false;
            }
            if (c == 't' && p + 4u <= n && std::memcmp(s + p, "true", 4u) == 0) { p += 4u; return true; }
            if (c == 'f' && p + 5u <= n && std::memcmp(s + p, "false", 5u) == 0) { p += 5u; return true; }
            if (c == 'n' && p + 4u <= n && std::memcmp(s + p, "null", 4u) == 0) { p += 4u; return true; }
            if (c == '-' || (c >= '0' && c <= '9')) {
                if (s[p] == '-') ++p;
                if (p >= n || s[p] < '0' || s[p] > '9') return false;
                while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
                if (p < n && s[p] == '.') {
                    ++p;
                    while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
                }
                if (p < n && (s[p] == 'e' || s[p] == 'E')) {
                    ++p;
                    if (p < n && (s[p] == '+' || s[p] == '-')) ++p;
                    while (p < n && s[p] >= '0' && s[p] <= '9') ++p;
                }
                return true;
            }
            return false;
        }
    };

    bool add_shard(const std::string& path, std::string& err) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open shard " + path; return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            err = "invalid shard size: " + path;
            return false;
        }
        const size_t fsz = (size_t)st.st_size;
#if defined(POSIX_FADV_SEQUENTIAL)
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        void* base = ::mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) {
            ::close(fd);
            err = "mmap failed for " + path;
            return false;
        }

        uint64_t hdr_len = 0ull;
        std::memcpy(&hdr_len, base, 8u);
        if (hdr_len == 0ull || 8ull + hdr_len > fsz) {
            ::munmap(base, fsz);
            ::close(fd);
            err = "corrupt safetensors header length in " + path;
            return false;
        }

        const uint32_t sidx = (uint32_t)shards_.size();
        shards_.push_back(StShard{path, fd, base, fsz});
        const size_t data_base = 8u + (size_t)hdr_len;
        tensors_.reserve(tensors_.size() + (size_t)hdr_len / 96u + 64u);

        StJsonCursor cur{static_cast<const char*>(base) + 8u, (size_t)hdr_len, 0u};
        if (!cur.consume('{')) {
            err = "corrupt safetensors header json in " + path + ": expected '{'";
            return false;
        }

        std::string tname, fkey, dtype_str;
        while (cur.p < cur.n) {
            cur.ws();
            if (cur.consume('}')) break;
            if (!cur.parse_string(tname) || !cur.consume(':')) {
                err = "corrupt safetensors header json in " + path + ": bad tensor key";
                return false;
            }
            if (tname == "__metadata__") {
                if (!cur.skip_value()) {
                    err = "corrupt safetensors header json in " + path + ": bad __metadata__";
                    return false;
                }
                cur.consume(',');
                continue;
            }
            if (!cur.consume('{')) {
                err = "corrupt safetensors header json in " + path + ": expected tensor object";
                return false;
            }
            dtype_str.clear();
            std::vector<int64_t> shape;
            int64_t off0 = -1, off1 = -1;
            bool has_dtype = false, has_shape = false, has_offs = false;

            while (cur.p < cur.n) {
                cur.ws();
                if (cur.consume('}')) break;
                if (!cur.parse_string(fkey) || !cur.consume(':')) {
                    err = "corrupt safetensors header json in " + path + ": bad field key";
                    return false;
                }
                if (fkey == "dtype") {
                    if (!cur.parse_string(dtype_str)) { err = "bad dtype in " + path; return false; }
                    has_dtype = true;
                } else if (fkey == "shape") {
                    if (!cur.consume('[')) { err = "bad shape in " + path; return false; }
                    shape.clear();
                    while (cur.p < cur.n) {
                        cur.ws();
                        if (cur.consume(']')) break;
                        int64_t dim = 0;
                        if (!cur.parse_int64(dim)) { err = "bad shape dim in " + path; return false; }
                        shape.push_back(dim);
                        cur.consume(',');
                    }
                    has_shape = true;
                } else if (fkey == "data_offsets") {
                    if (!cur.consume('[')) { err = "bad data_offsets in " + path; return false; }
                    if (!cur.parse_int64(off0) || !cur.consume(',') ||
                        !cur.parse_int64(off1) || !cur.consume(']')) {
                        err = "bad data_offsets pair in " + path;
                        return false;
                    }
                    has_offs = true;
                } else {
                    if (!cur.skip_value()) { err = "bad tensor field in " + path; return false; }
                }
                cur.consume(',');
            }
            cur.consume(',');

            if (has_dtype && has_shape && has_offs &&
                off0 >= 0 && off1 >= off0 && data_base + (size_t)off1 <= fsz) {
                StTensorInfo info{};
                info.name      = tname;
                info.dtype     = parse_dtype(dtype_str);
                info.shard_idx = sidx;
                info.data_off  = data_base + (size_t)off0;
                info.nbytes    = (size_t)(off1 - off0);
                info.shape     = std::move(shape);
                tensors_[info.name] = std::move(info);
            }
        }
        return true;
    }

    std::vector<StShard>                          shards_;
    std::unordered_map<std::string, StTensorInfo> tensors_;
};

} /* namespace m5 */
} /* namespace sparkles */
