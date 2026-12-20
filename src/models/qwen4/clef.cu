// Native Clef-2 text head for Sparkles Qwen4. One owner, one device, no host hidden rows.
#include "qwen4_config.h"
#include "qwen4_kernels.h"
#include <numeric>
#include <sys/stat.h>
#include <array>
#include "qwen4_bpe.h"
#include "sparkles_json.h"
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include "clef_head.h"
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "qwen4_backend.h"
#include "qwen4_vision.h"
namespace clef {
using B = __nv_bfloat16;
using sparkles::JsonValue;
using std::string;
constexpr int D = 2048, W = 1024, F = 4096, V = 248320, Context = joint::context, Threads = 256;
// Peak at 64K: BF16 sequence + projection (384 MiB), normalized memory
// and K/V (384 MiB), score tile (128 MiB), option buffers and alignment.
// Reserve once, including the conservative bound of 64 x 255 options.
constexpr size_t ArenaBytes = 1280ull << 20;
#define REQUIRE(x)                                                                                           \
    do {                                                                                                     \
        if (!(x))                                                                                            \
            throw std::runtime_error(#x);                                                                    \
    } while (0)
#define GPU(x)                                                                                               \
    do {                                                                                                     \
        cudaError_t e_ = (x);                                                                                \
        if (e_)                                                                                              \
            throw std::runtime_error(cudaGetErrorString(e_));                                                \
    } while (0)

struct Span {
    int begin, end, index;
}; // token ranges or grouped option ranges

__device__ float reduce(float v, bool maximum = false) {
    __shared__ float a[Threads];
    int i = threadIdx.x;
    a[i] = v;
    __syncthreads();
    for (int d = Threads / 2; d; d /= 2) {
        if (i < d)
            a[i] = maximum ? fmaxf(a[i], a[i + d]) : a[i] + a[i + d];
        __syncthreads();
    }
    float r = a[0];
    __syncthreads();
    return r;
}

__global__ void norm(B* out, const B* x, const B* w, const B* bias, int width) {
    int base = blockIdx.x * width;
    float sum = 0, ss = 0;
    for (int j = threadIdx.x; j < width; j += Threads)
        sum += float(x[base + j]);
    float mean = reduce(sum) / width;
    for (int j = threadIdx.x; j < width; j += Threads) {
        float d = float(x[base + j]) - mean;
        ss += d * d;
    }
    float inv = rsqrtf(reduce(ss) / width + 1e-5f);
    for (int j = threadIdx.x; j < width; j += Threads)
        out[base + j] = B((float(x[base + j]) - mean) * inv * float(w[j]) + float(bias[j]));
}

__global__ void convert(B* out, const float* x) {
    int i = blockIdx.x * Threads + threadIdx.x;
    out[i] = B(x[i]);
}

__global__ void pool(B* out, const B* x, const Span* spans, const int* ids) {
    auto s = spans[blockIdx.x];
    for (int j = threadIdx.x; j < D; j += Threads) {
        float sum = 0;
        for (int t = s.begin; t < s.end; t++)
            sum += float(x[(ids ? ids[t] : t) * D + j]);
        out[blockIdx.x * D + j] = B(sum / (s.end - s.begin));
    }
}

__global__ void add(B* x, const B* y, const Span* rows = nullptr, bool broadcast = false) {
    int r = blockIdx.x, src = rows ? rows[r].index : (broadcast ? 0 : r);
    for (int j = threadIdx.x; j < W; j += Threads)
        x[r * W + j] = B(float(x[r * W + j]) + float(y[src * W + j]));
}

__global__ void finish_linear(B* x, const B* bias, int width, bool gelu) {
    for (int j = threadIdx.x; j < width; j += Threads) {
        int k = blockIdx.x * width + j;
        float v = float(B(float(x[k]) + float(bias[j])));
        x[k] = B(gelu ? v * .5f * (1.f + erff(v * .70710678118655f)) : v);
    }
}

__global__ void softmax(B* x, int n) {
    x += blockIdx.x * n;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n; j += Threads)
        m = fmaxf(m, float(x[j]));
    m = reduce(m, true);
    float s = 0;
    for (int j = threadIdx.x; j < n; j += Threads)
        s += expf(float(x[j]) - m);
    s = reduce(s);
    for (int j = threadIdx.x; j < n; j += Threads)
        x[j] = B(expf(float(x[j]) - m) / s);
}

__global__ void summarize(B* out, const B* fields, const B* options, const Span* groups) {
    int r = blockIdx.x, i = threadIdx.x;
    auto g = groups[r];
    __shared__ float a[Threads];
    float dot = 0;
    if (g.begin + i < g.end)
        for (int k = 0; k < W; k++)
            dot += float(options[(g.begin + i) * W + k]) * float(fields[r * W + k]);
    float z = g.begin + i < g.end ? float(B(dot)) / 32.f : -INFINITY;
    float e = expf(z - reduce(z, true));
    a[i] = float(B(e / reduce(e)));
    __syncthreads();
    for (int j = i; j < W; j += Threads) {
        float sum = 0;
        for (int k = g.begin; k < g.end; k++)
            sum += float(B(a[k - g.begin] * float(options[k * W + j])));
        out[r * W + j] = B(sum);
    }
}

// Build the residual scorer input and both normalized similarity terms.
__global__ void features(B* out, float* cosines, const B* field, const B* opts, const B* question,
                         const B* global, const B* lex, const Span* spans) {
    int r = blockIdx.x, f = spans[r].index;
    for (int j = threadIdx.x; j < W; j += Threads) {
        float a = float(field[f * W + j]), b = float(opts[r * W + j]);
        B* p = out + r * 4 * W + j;
        p[0] = B(a);
        p[W] = B(b);
        p[2 * W] = B(a * b);
        p[3 * W] = B(fabsf(a - b));
    }
    for (int prior = 0; prior < 2; prior++) {
        int n = prior ? D : W;
        float aa = 0, bb = 0;
        float x[8], y[8];
        for (int j = threadIdx.x, k = 0; j < n; j += Threads, k++) {
            x[k] = prior ? float(B(float(question[f * D + j]) + float(global[j]))) : float(field[f * W + j]);
            y[k] = prior ? float(lex[r * D + j]) : float(opts[r * W + j]);
            aa += x[k] * x[k];
            bb += y[k] * y[k];
        }
        float ax = fmaxf(1e-12f, float(B(sqrtf(reduce(aa)))));
        float by = fmaxf(1e-12f, float(B(sqrtf(reduce(bb)))));
        float sum = 0;
        for (int k = 0; k < n / Threads; k++)
            sum += float(B(x[k] / ax)) * float(B(y[k] / by));
        float dot = reduce(sum);
        if (!threadIdx.x)
            cosines[2 * r + prior] = float(B(dot));
    }
}

__global__ void score(float* out, const float* cosines, const B* residual, const B* prior, const B* joint,
                      const B* gate) {
    int i = blockIdx.x;
    float a = float(B(expf(fminf(float(*prior), logf(100.f)))));
    float b = float(B(expf(fminf(float(*joint), logf(100.f)))));
    float g = float(B(1.f / (1.f + expf(-float(*gate)))));
    float p = float(B(a * cosines[2 * i + 1]));
    float j = float(B(float(B(b * cosines[2 * i])) + float(residual[i])));
    out[i] = float(B(p + float(B(g * j))));
}

// Read only requested BF16 tensors; reject incompatible shapes and file offsets.
struct File {
    std::ifstream in;
    JsonValue h;
    uint64_t base, size;
    explicit File(string path) : in(path, std::ios::binary) {
        in.seekg(0, std::ios::end);
        size = in.tellg();
        in.seekg(0);
        uint64_t n = 0;
        REQUIRE(in.read((char*)&n, 8) && n && n <= 16 * 1024 * 1024 && n + 8 <= size);
        base = n + 8;
        string s(n, ' ');
        REQUIRE(in.read(s.data(), n) && sparkles::JsonParser::parse(s, h, nullptr) && h.is_object());
    }
    void read(const string& name, B* dst, std::initializer_list<int> shape) {
        auto t = h.get(name);
        REQUIRE(t && t->str_or("dtype", "") == "BF16");
        auto s = t->get("shape"), o = t->get("data_offsets");
        REQUIRE(s && s->is_array() && s->arr.size() == shape.size() && o && o->arr.size() == 2);
        int64_t a, b, d;
        int i = 0;
        size_t bytes = 2;
        for (int dim : shape) {
            REQUIRE(s->arr[i++].try_int64(d) && d == dim);
            bytes *= dim;
        }
        REQUIRE(o->arr[0].try_int64(a) && o->arr[1].try_int64(b) && a >= 0 && b >= a &&
                uint64_t(b - a) == bytes && uint64_t(b) <= size - base);
        in.seekg(base + a);
        std::vector<char> buf(std::min<size_t>(bytes, 8 << 20));
        for (size_t j = 0; j < bytes; j += buf.size()) {
            size_t n = std::min(buf.size(), bytes - j);
            REQUIRE(in.read(buf.data(), n));
            GPU(cudaMemcpy((char*)dst + j, buf.data(), n, cudaMemcpyHostToDevice));
        }
    }
};

struct Record {
    int n;
    std::vector<Span> fields, options, groups;
};

struct Head final : joint::Head {
    int encode(const char*, int, int*, int) override;
    int run(const int*, int, const int*, int, float*, int) override;
    bool has_vision = false;
    bool vision() const override { return has_vision; }
    bool prepare_image(const std::vector<uint8_t>& bytes, sparkles::ImageSpanPayload& image) override {
        string err;
        return has_vision && sparkles::prepare_qwen4_image(bytes.data(), bytes.size(), image, err, 2097152);
    }
    int slice(const int*, int, const int*, int, float*, int, int, int,
              const std::vector<sparkles::ImageSpanPayload>&) override;
    const string dir;
    explicit Head(const string& root) : dir(root), weights(dir + "/hf/joint_head.safetensors") {}

    sparkles::Qwen4Tokenizer tokenizer;
    Qwen4Engine* engine = nullptr;
    Qwen4Engine* owner = nullptr; // borrowed, lives until after the scheduler and this head
    size_t weight_bytes = 0;
    int device = -1;
    using Stamp = std::array<uint64_t, 5>;
    std::array<Stamp, 3> files{};
    std::array<Stamp, 3> stamps() const {
        auto stamp = [&](const char* name) -> Stamp {
            struct stat s{};
            REQUIRE(stat((dir + name).c_str(), &s) == 0);
            return {uint64_t(s.st_dev), uint64_t(s.st_ino), uint64_t(s.st_size),
                    uint64_t(s.st_mtim.tv_sec), uint64_t(s.st_mtim.tv_nsec)};
        };
        return {stamp("/clef.q4gb10"), stamp("/hf/joint_head.safetensors"),
                stamp("/hf/model-00032-of-00033.safetensors")};
    }
    cublasHandle_t blas = nullptr;
    float* hidden = nullptr;
    B *lex = nullptr, *arena = nullptr;
    size_t used = 0;
    int lanes = 0;
    File weights;
    std::map<string, B*> tensors;

    ~Head() override { release_device(); }

    void release_device() noexcept override {
        if (engine)
            qwen4_engine_free(engine);
        if (blas)
            cublasDestroy(blas);
        engine = nullptr;
        blas = nullptr;
        for (auto& kv : tensors)
            cudaFree(kv.second);
        cudaFree(arena);
        cudaFree(lex);
        cudaFree(hidden);
        arena = lex = nullptr;
        hidden = nullptr;
        tensors.clear();
        weight_bytes = used = 0;
    }

    void init(int batch, Qwen4Engine* primary = nullptr) {
        REQUIRE(batch >= 0 && batch <= 8);
        lanes = batch;
        REQUIRE(tokenizer.load(dir + "/hf"));
        GPU(cudaGetDevice(&device));
        owner = primary;
        has_vision = qwen4_engine_has_vision(owner);
        if (owner && std::getenv("SPARKLES_CLEF_RELEASE_SECONDS")) files = stamps();
        allocate_device();
    }

    void restore_device() override {
        GPU(cudaSetDevice(device));
        REQUIRE(owner && !engine && files == stamps());
        try {
            allocate_device();
            REQUIRE(files == stamps());
        } catch (...) {
            release_device();
            throw;
        }
    }

    void allocate_device() {
        const int batch = lanes;
        GPU(cudaMalloc(&hidden, size_t(Context) * D * sizeof(float)));
        if (batch) {
            Qwen4RuntimeOptions o;
            o.ple_fp8_file = dir == "." ? "clef.ple" : dir + "/clef.ple";
            o.ple_disk = !owner || qwen4_engine_is_ple_disk(owner);
            o.ple_fp8 = true;
            o.ple_owner = owner;
            if (has_vision) o.vision_owner = owner;
            o.max_ctx = Context;
            // Only slot zero ever owns a long or visual request. Permanently
            // map disjoint pages for the short slots without six 64K caches.
            constexpr int page = qwen4::KV_PAGE_TOKENS;
            static_assert(Context % page == 0 && joint::short_context % page == 0);
            o.paged_kv = true;
            o.kv_pool_pages = (Context + (batch - 1) * joint::short_context) / page;
            o.prefill_chunk = 2048;
            o.max_batch = batch;
            o.mtp_depth = 0;
            o.use_cuda_graph = false;
            o.hidden_out = hidden;
            engine = qwen4_engine_load((dir + "/clef.q4gb10").c_str(), nullptr, o);
            REQUIRE(engine && qwen4_engine_config(engine).vocab_size == V);
            std::vector<int32_t> pages(o.kv_pool_pages);
            std::iota(pages.begin(), pages.end(), 0);
            size_t offset = 0;
            for (int i = 0; i < batch; ++i) {
                const size_t count = (i == 0 ? Context : joint::short_context) / page;
                REQUIRE(qwen4_engine_set_session_pages(engine, i, pages.data() + offset, count));
                offset += count;
            }
        }
        REQUIRE(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
        GPU(cudaMalloc(&lex, size_t(V) * D * sizeof(B)));
        File(dir + "/hf/model-00032-of-00033.safetensors").read("lm_head.weight", lex, {V, D});
        GPU(cudaMalloc(&arena, ArenaBytes));
    }

    B* w(const string& name, std::initializer_list<int> shape) {
        auto& p = tensors[name];
        if (!p) {
            size_t bytes = 2;
            for (int x : shape)
                bytes *= x;
            GPU(cudaMalloc(&p, bytes));
            weights.read(name, p, shape);
            weight_bytes += bytes;
        }
        return p;
    }
    template <typename T = B> T* alloc(size_t n) {
        size_t start = used;
        used += (sizeof(T) * n + 255) & ~size_t(255);
        REQUIRE(used <= (ArenaBytes));
        return (T*)((char*)arena + start);
    }
    template <typename T> T* upload(const T* src, size_t n) {
        T* dst = alloc<T>(n);
        GPU(cudaMemcpyAsync(dst, src, n * sizeof(T), cudaMemcpyHostToDevice));
        return dst;
    }
    B* ln(const string& name, B* x, int n, int dim = W) {
        B* out = alloc(n * dim);
        norm<<<n, Threads>>>(out, x, w(name + ".weight", {dim}), w(name + ".bias", {dim}), dim);
        return out;
    }
    B* linear(const string& name, B* x, int rows, int in, int out, bool bias = true, bool gelu = false,
              int slice = -1) {
        bool qkv = slice >= 0;
        int width = qkv ? 3 * out : out, offset = qkv ? slice * out : 0;
        string prefix = name + (qkv ? "_" : ".");
        B* weight = w(prefix + "weight", {width, in}) + offset * in;
        B* result = alloc(rows * out);
        float alpha = 1, beta = 0;
        REQUIRE(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &alpha, weight, CUDA_R_16BF, in,
                             x, CUDA_R_16BF, in, &beta, result, CUDA_R_16BF, out, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        if (bias)
            finish_linear<<<rows, Threads>>>(result, w(prefix + "bias", {width}) + offset, out, gelu);
        return result;
    }
    // Sixteen interleaved heads. Bound temporary scores even at 64K context.
    void attention(const string& name, B* residual, B* query, int n, B* memory, int m) {
        string proj = name + ".in_proj";
        B* q = linear(proj, query, n, W, W, true, false, 0);
        B* k = linear(proj, memory, m, W, W, true, false, 1);
        B* v = linear(proj, memory, m, W, W, true, false, 2);
        B* a = alloc(W * n);
        int tile = std::min(n, 64);
        B* prob = alloc(tile * m * 16);
        float scale = .125f, one = 1, zero = 0;
        for (int i = 0; i < n; i += tile) {
            int b = std::min(tile, n - i);
            REQUIRE(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m, b, 64, &scale, k,
                                               CUDA_R_16BF, W, 64, q + i * W, CUDA_R_16BF, W, 64, &zero, prob,
                                               CUDA_R_16BF, m, m * b, 16, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
            softmax<<<16 * b, Threads>>>(prob, m);
            REQUIRE(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, 64, b, m, &one, v, CUDA_R_16BF,
                                               W, 64, prob, CUDA_R_16BF, m, m * b, &zero, a + i * W,
                                               CUDA_R_16BF, W, 64, 16, CUBLAS_COMPUTE_32F,
                                               CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS);
        }
        auto out = linear(name + ".out_proj", a, n, W, W);
        add<<<n, Threads>>>(residual, out);
    }
    void ff(string p, B* x, int n, bool router) {
        auto y = ln(p + (router ? "feedforward_norm" : "norm3"), x, n);
        auto z = linear(p + (router ? "feedforward.0" : "linear1"), y, n, W, F, true, true);
        auto out = linear(p + (router ? "feedforward.3" : "linear2"), z, n, F, W);
        add<<<n, Threads>>>(x, out);
    }
    void infer(const Record& r, const int* ids, float* h, float* out) {
        used = 0;
        int n = r.n, q = r.fields.size(), o = r.options.size();
        auto tokens = upload(ids, n);
        auto fields = upload(r.fields.data(), q);
        auto groups = upload(r.groups.data(), q);
        auto options = upload(r.options.data(), o);
        auto seq = alloc(n * D);
        size_t mark = used;
        auto tmp = alloc(n * D);
        convert<<<n * D / Threads, Threads>>>(tmp, h);
        norm<<<n, Threads>>>(seq, tmp, w("hidden_norm.weight", {D}), w("hidden_norm.bias", {D}), D);
        used = mark;
        auto memory = linear("memory_projection", seq, n, D, W, false);
        auto global = seq + (n - 1) * D;
        auto question = alloc(q * D), lexical = alloc(o * D);
        pool<<<q, Threads>>>(question, seq, fields, nullptr);
        pool<<<o, Threads>>>(lexical, lex, options, tokens);
        auto ctx = alloc(o * D);
        pool<<<o, Threads>>>(ctx, seq, options, nullptr);
        auto routed = linear("option_context_projection", ctx, o, D, W, false);
        mark = used;
        auto l = linear("option_lexical_projection", lexical, o, D, W, false);
        auto oq = linear("option_question_projection", question, q, D, W, false);
        add<<<o, Threads>>>(routed, l);
        add<<<o, Threads>>>(routed, oq, options);
        for (int i = 0; i < 2; i++) {
            used = mark;
            string p = "evidence_layers." + std::to_string(i) + ".";
            attention(p + "attention", routed, ln(p + "query_norm", routed, o), o,
                      ln(p + "memory_norm", memory, n), n);
            used = mark;
            ff(p, routed, o, true);
        }
        used = mark;
        auto x = linear("question_projection", question, q, D, W, false);
        mark = used;
        auto summary = alloc(q * W);
        summarize<<<q, Threads>>>(summary, x, routed, groups);
        auto s = ln("option_summary_norm", summary, q);
        auto g = linear("global_projection", global, 1, D, W, false);
        add<<<q, Threads>>>(x, s);
        add<<<q, Threads>>>(x, g, nullptr, true);
        add<<<q, Threads>>>(x, w("type_embedding.weight", {3, W}), fields);
        for (int i = 0; i < 4; i++) {
            string p = "layers." + std::to_string(i) + ".";
            used = mark;
            auto y = ln(p + "norm1", x, q);
            attention(p + "self_attn", x, y, q, y, q);
            used = mark;
            attention(p + "multihead_attn", x, ln(p + "norm2", x, q), q, memory, n);
            used = mark;
            ff(p, x, q, false);
        }
        used = mark;
        auto f = ln("field_norm", x, q), opt = ln("option_norm", routed, o);
        auto feat = alloc(o * 4 * W);
        auto cosines = alloc<float>(2 * o);
        features<<<o, Threads>>>(feat, cosines, f, opt, question, global, lexical, options);
        auto dense = linear("residual_scorer.0", feat, o, 4 * W, W, true, true);
        auto residual = linear("residual_scorer.3", dense, o, W, 1);
        auto logits = alloc<float>(o);
        score<<<o, 1>>>(logits, cosines, residual, w("prior_logit_scale", {}), w("joint_logit_scale", {}),
                        w("residual_gate", {}));
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(out, logits, o * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::getenv("SPARKLES_MEMORY_REPORT"))
            std::fprintf(stderr, "[memory] joint_weights=%zu joint_fixed=%zu\n", weight_bytes,
                         ArenaBytes + size_t(Context) * D * sizeof(float) + size_t(V) * D * sizeof(B));
        for (int i = 0; i < o; i++)
            REQUIRE(std::isfinite(out[i]));
    }
};

// Wire format (all int32): batch, then n, q, (type, start, end, count,
// (start, end)...) per question. Span offsets are always local to a record.
std::vector<Record> parse(const int* data, int len, int rows, int scores, int lanes) {
    auto next = [&]() {
        REQUIRE(len > 0);
        --len;
        return *data++;
    };
    int batch = next();
    REQUIRE(batch >= 1 && batch <= std::max(1, lanes) && rows > 0 && rows <= Context);
    std::vector<Record> records(batch);
    for (auto& r : records) {
        r.n = next();
        int q = next(), last = 0;
        REQUIRE(r.n > 0 && r.n <= rows && q >= 1 && q <= 64);
        rows -= r.n;
        if (batch > 1)
            REQUIRE(r.n >= 128 && r.n <= joint::short_context && (r.n < 384) == (records.front().n < 384));
        auto span = [&](int index) {
            Span s{next(), next(), index};
            REQUIRE(s.begin >= last && s.begin < s.end && s.end <= r.n);
            last = s.end;
            return s;
        };
        for (int j = 0; j < q; j++) {
            int type = next();
            REQUIRE(type >= 0 && type <= 2);
            r.fields.push_back(span(type));
            int count = next(), start = r.options.size();
            REQUIRE(count >= 2 && count <= 255 && count <= scores && (type != 0 || count == 2));
            scores -= count;
            r.groups.push_back({start, start + count, j});
            for (int i = 0; i < count; i++)
                r.options.push_back(span(j));
        }
    }
    REQUIRE(!len && !rows && !scores);
    return records;
}
} // namespace clef
std::unique_ptr<joint::Head> joint::load_head(const std::string& dir,
                                              sparkles::SparklesBackend* primary) try {
    auto* owner = primary ? sparkles::clef_source(primary) : nullptr;
    REQUIRE(!primary || owner);
    auto head = std::make_unique<clef::Head>(dir);
    head->init(6, owner);
    return head;
} catch (const std::exception& e) {
    fprintf(stderr, "Clef-2 load failed in %s: %s\n", dir.c_str(), e.what());
    return nullptr;
}

namespace clef {
// Resume exactly one stable long-prefill slice. Only one long request owns
// slot zero. A new request always resets it, including after cancellation.
int Head::slice(const int* ids, int n, const int* meta, int len, float* out, int scores, int start,
                int end, const std::vector<sparkles::ImageSpanPayload>& media) try {
    REQUIRE(engine && ids && meta && out && n > 0 && (!media.empty() || n > joint::short_context) && n <= Context);
    REQUIRE(start >= 0 && start < end && start % 256 == 0 && end % 256 == 0 && end <= ((n + 255) & ~255) &&
            end - start <= 2048);
    auto records = parse(meta, len, n, scores, 1);
    if (!start) {
        for (int i = 0; i < n; i++)
            REQUIRE(ids[i] >= 0 && ids[i] < V);
        qwen4_engine_reset(engine);
    }
    std::vector<int> padded(ids, ids + n);
    padded.resize((n + 255) & ~255, 0);
    std::vector<Qwen4VisionSpan> spans;
    spans.reserve(media.size());
    for (const auto& image : media) {
        auto* prep = static_cast<const Qwen4VisionPreprocessedImage*>(image.backend_data.get());
        REQUIRE(has_vision && prep && prep->num_tokens == image.meta.tok_len);
        spans.push_back({image.meta.tok_offset, prep->num_tokens, prep->grid_t, prep->grid_h, prep->grid_w,
                prep->content_hash, prep->patches_f32.data(), prep->num_patches});
    }
    REQUIRE(qwen4_engine_clef_long(engine, padded.data(), end, end - start, start, spans.data(), spans.size()));
    REQUIRE(qwen4_engine_ple_step_ok(engine));
    if (end >= n)
        infer(records[0], ids, hidden, out);
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "clef_slice: %s\n", e.what());
    return -1;
}

int Head::encode(const char* text, int bytes, int* out, int cap) try {
    REQUIRE(bytes >= 0 && cap >= 0 && cap <= Context);
    if (!bytes)
        return 0;
    if (!cap)
        return -1;
    std::vector<int32_t> ids;
    if (!tokenizer.encode_bounded(std::string_view(text, bytes), true, cap, ids) || ids.size() > size_t(cap))
        return -1;
    std::copy(ids.begin(), ids.end(), out);
    return int(ids.size());
} catch (...) {
    return -1;
}

int Head::run(const int* ids, int n, const int* meta, int len, float* out, int scores) try {
    REQUIRE(engine && ids && meta && out && n > 0 && n <= 2032);
    auto records = parse(meta, len, n, scores, lanes);
    for (int i = 0; i < n; i++)
        REQUIRE(ids[i] >= 0 && ids[i] < V);
    qwen4_engine_reset(engine);
    std::vector<Qwen4RaggedChunkItem> batch(records.size());
    int offset = 0;
    for (size_t i = 0; i < batch.size(); i++) {
        batch[i].sess = i;
        batch[i].tokens = ids + offset;
        batch[i].tok_len = records[i].n;
        offset += records[i].n;
    }
    REQUIRE(qwen4_engine_prefill_ragged_chunks(engine, batch.size(), batch.data(), nullptr));
    REQUIRE(qwen4_engine_ple_step_ok(engine));
    offset = 0;
    for (const auto& r : records) {
        infer(r, ids + offset, hidden + offset * D, out);
        offset += r.n;
        out += r.options.size();
    }
    return 0;
} catch (const std::exception& e) {
    fprintf(stderr, "Clef-2 run: %s\n", e.what());
    return -1;
}
} // namespace clef
