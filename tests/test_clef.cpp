// CPU-only integration: real scheduler, HTTP parser, tokenizer and response formatting.
// No CUDA linkage. --gc-sections removes the regular server entry point.
#define main unused_server_main
#include "sparkles_server.cpp"
#undef main
#include "models/qwen4/qwen4_bpe.h"
#include "models/qwen4/load_workers.h"
#include <cassert>
#include <iostream>
#ifdef CLEF_TEST_VISION
#include "models/qwen4/qwen4_backend.h"
#endif

static Qwen4Tokenizer bpe;
static std::string trace;
static int last_batch, position;
static bool inject_error, throw_error;
struct MockHead final : joint::Head {
    int releases = 0, restores = 0;
    bool fail_restore = false;
    std::function<void()> on_restore;
    void release_device() noexcept override { ++releases; }
    void restore_device() override {
        ++restores;
        if (on_restore) on_restore();
        if (fail_restore) throw std::runtime_error("restore failed");
    }
    bool vision() const override { return true; }
    bool prepare_image(const std::vector<uint8_t>& bytes, ImageSpanPayload& out) override {
#ifdef CLEF_TEST_VISION
        std::string err;
        return prepare_qwen4_image(bytes.data(), bytes.size(), out, err, 2097152);
#else
        if (bytes.empty()) return false;
        out.meta.tok_len = 64;
        return true;
#endif
    }
    int encode(const char* text, int size, int* out, int cap) {
        std::vector<int32_t> tokens;
        if (!bpe.encode_bounded(std::string_view(text, size), true, cap, tokens))
            return -1;
        if (tokens.size() > size_t(cap))
            return -1;
        std::copy(tokens.begin(), tokens.end(), out);
        return tokens.size();
    }
    int run(const int*, int n, const int* meta, int, float* out, int count) {
        if (throw_error) throw std::runtime_error("mock run");
        trace += 'S';
        last_batch = meta[0];
        assert(n <= 2032 && last_batch <= 6);
        for (int i = 0; i < count; i++)
            out[i] = float(i % 3);
        return inject_error ? -1 : 0;
    }
    int slice(const int*, int n, const int* meta, int len, float* out, int count, int start, int end, const std::vector<ImageSpanPayload>& images) {
        if (throw_error) throw std::runtime_error("mock slice");
        for (size_t i = 0; i < images.size(); ++i)
            assert(images[i].meta.tok_offset == 37 + i * 66 && images[i].meta.tok_len == 64);
        assert(len > 3 && meta[0] == 1 && meta[1] == n && meta[2] == 3);
        if (!start)
            position = 0;
        assert(position == start && end - start <= 2048 && end % 256 == 0);
        position = end;
        trace += 'L';
        if (end >= n)
            std::fill_n(out, count, 0.f);
        return 0;
    }
};

struct Chat final : SparklesBackend {
    BackendCapabilities c{};
    unsigned pos = 0;
    Chat() {
        c.max_ctx = 4096;
        c.vocab_size = 248320;
        c.prefill_chunk_cap = 2048;
    }
    const BackendCapabilities& caps() const override { return c; }
    double gpu_allocated_gb() const override { return 0; }
    void sync_stream() override {}
    void reset_session(uint32_t) override { pos = 0; }
    uint32_t session_pos(uint32_t) const override { return pos; }
    bool set_session_pages(uint32_t, const int32_t*, uint32_t) override { return true; }
    bool copy_kv_page(int32_t, int32_t) override { return true; }
    bool prefill_chunk(uint32_t, const int32_t*, uint32_t n, bool compute, const SamplingParams*,
                       int32_t* next, bool) override {
        trace += 'P';
        pos += n;
        if (compute)
            *next = 7;
        return true;
    }
    bool decode_batch(uint32_t n, const uint32_t*, const int32_t*, const SamplingParams*,
                      int32_t* out) override {
        assert(n == 1);
        trace += 'D';
        ++pos;
        *out = 8;
        return true;
    }
};

static void check_peer_admission() {
    Chat primary, extra;
    SchedulerConfig cfg;
    cfg.stable_greedy = true;
    cfg.pin_pcores = false;
    SparklesScheduler a(&primary, cfg), b(&extra, cfg);
    GreedyDispatcher dispatch;
    dispatch.peer = &b;
    RequestSpec req;
    req.prompt_tokens = {1, 2, 3};
    req.max_tokens = 4;
    auto x = dispatch.submit(a, req);
    auto y = dispatch.submit(a, req);
    auto z = dispatch.submit(a, req);
    assert(a.stats().waiting_requests == 2 && b.stats().waiting_requests == 1);
    y->cancel();
    b.step_once();
    assert(y->done);
    req.sampling.temperature = 0.7f;
    auto sampled = dispatch.submit(a, req);
    req.sampling.top_k = 1;
    req.max_tokens = 4097;
    auto large = dispatch.submit(a, req);
    assert(b.stats().waiting_requests == 0);
    req.max_tokens = 4;
    auto next = dispatch.submit(a, req);
    assert(b.stats().waiting_requests == 1);
    large->cancel();
    int limit = 32;
    while (a.has_pending_work() || b.has_pending_work()) {
        assert(--limit > 0);
        a.step_once();
        b.step_once();
    }
    assert(x->done && z->done && sampled->done && large->done && next->done);
    assert(next->completion_tokens == 4 && sampled->completion_tokens == 4);
    trace.clear();
}

static void check_greedy_barrier() {
    Chat chat;
    chat.c.max_batch = 3;
    SchedulerConfig cfg;
    cfg.pin_pcores = false;
    cfg.stable_greedy = true;
    SparklesScheduler scheduler(&chat, cfg);
    auto submit = [&](float temp, uint32_t k) {
        RequestSpec req;
        req.sampling.temperature = temp;
        req.sampling.top_k = k;
        req.prompt_tokens = {1, 2, 3};
        req.max_tokens = 4;
        return scheduler.submit(std::move(req));
    };
    trace.clear();
    auto a = submit(0, 0), b = submit(0.7f, 8), c = submit(0.7f, 1);
    scheduler.step_once();
    assert(trace == "P" && scheduler.stats().waiting_requests == 2);
    scheduler.step_once();
    assert(trace == "PD");
    a->cancel();
    int limit = 16;
    while (scheduler.has_pending_work()) {
        assert(--limit > 0);
        scheduler.step_once();
    }
    assert(trace == "PDPDDDPDDD");
    assert(a->done && b->done && c->done);
    assert(a->completion_tokens == 2 && b->completion_tokens == 4 && c->completion_tokens == 4);
    assert(scheduler.stats().active_slots == 0);
    trace.clear();
}

static std::string post(ServerContext& ctx, std::string body, int status, int budget = 5000,
                        std::string path = "/v1/systemone") {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    std::string wire = "POST " + path + " HTTP/1.1\r\nContent-Type: application/json\r\nX-Timeout-Ms: " +
                       std::to_string(budget) + "\r\nContent-Length: " + std::to_string(body.size()) +
                       "\r\n\r\n" + body;
    assert(write(fd[1], wire.data(), wire.size()) == ssize_t(wire.size()));
    assert(!handle_client(fd[0], &ctx, [](int) {}));
    close(fd[0]);
    std::string response;
    char buf[4096];
    ssize_t n;
    while ((n = read(fd[1], buf, sizeof buf)) > 0)
        response.append(buf, n);
    close(fd[1]);
    assert(response.find("HTTP/1.1 " + std::to_string(status)) == 0);
    return response.substr(response.find("\r\n\r\n") + 4);
}

static void check_webp() {
    // Static, lossless 4x3 RGB (19, 105, 204).
    const uint8_t bytes[] = {82, 73, 70, 70, 30, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76, 17, 0, 0, 0, 47, 3, 128, 0, 0, 7, 208, 180, 78, 148, 185, 255, 129, 136, 232, 127, 0, 0};
    uint32_t w, h;
    std::vector<uint8_t> rgb;
    std::string err;
    auto decode = [&](size_t len, uint64_t limit) {
        return sparkles::decode_image_rgb(bytes, len, w, h, rgb, err, 128, limit);
    };
    assert(!decode(sizeof(bytes) - 1, 12));
    assert(!decode(sizeof(bytes), 11) && !w && !h && rgb.empty());
    if (sparkles::detail::webp_decoder().decode) {
        assert(decode(sizeof(bytes), 12) && w == 4 && h == 3 && rgb.size() == 36);
        for (size_t i = 0; i < rgb.size(); i += 3)
            assert(rgb[i] == 19 && rgb[i+1] == 105 && rgb[i+2] == 204);
    } else {
        assert(!decode(sizeof(bytes), 12) && err.find("libwebp") != std::string::npos);
    }
}

int main(int argc, char** argv) {
    // A resource error during a cold reload must not kill the chat process.
    {
        std::atomic<bool> failed{false};
        std::atomic<int> ended{0};
        int launched = 0;
        qwen4::load_workers(8, failed, [&](size_t) {
            while (!failed.load()) std::this_thread::yield();
            ++ended;
        }, [&](auto fn) {
            if (launched == 2) throw std::runtime_error("partial launch");
            ++launched;
            return std::thread(fn);
        });
        assert(failed && ended == 2);
        failed = false;
        qwen4::load_workers(4, failed, [](size_t) { throw std::bad_alloc(); });
        assert(failed);
        failed = false;
        qwen4::load_workers(4, failed, [&](size_t) { ++ended; });
        assert(!failed && ended == 6);
    }
    check_webp();
    check_greedy_barrier();
    check_peer_admission();
    assert(argc >= 2 && bpe.load(argv[1]));
    joint::Lane lane(std::make_unique<MockHead>());
    auto make = [&](const std::string& body) {
        return lane.prepare(body, joint::Clock::now() + std::chrono::seconds(15));
    };
    if (argc == 3) {
        std::string line;
        while (std::getline(std::cin, line)) {
            auto j = make(line);
            for (auto id : j->ids)
                std::cout << id << " ";
            std::cout << "|";
            for (auto x : j->meta)
                std::cout << x << " ";
#ifdef CLEF_TEST_VISION
            std::cout << "|";
            for (const auto& img : j->media)
                std::cout << " " << img.meta.grid_t << " " << img.meta.grid_h << " " << img.meta.grid_w;
#endif
            std::cout << "\n";
        }
        return 0;
    }
    std::string body =
        R"({"model":"clef-2-q4gb10","state":"确认","questions":{"a":{"type":"choice","criteria":{"z":"cancel","a":"do it"}},"b":{"type":"noul"},"c":{"type":"score","criteria":["low","mid","high"]}}})";
    // The idle check runs on the scheduler, never in the submitting thread.
    {
        auto mock = std::make_unique<MockHead>();
        auto* counts = mock.get();
        joint::Lane lazy(std::move(mock), std::chrono::milliseconds(1));
        auto idle = []{ std::this_thread::sleep_for(std::chrono::milliseconds(4)); };
        idle();
        assert(!lane.tick(false) && std::string(lane.residency()) == "resident");
        assert(!lazy.tick(true) && counts->releases == 0);
        assert(lazy.tick(false) && counts->releases == 1 && lazy.healthy());
        assert(std::string(lazy.residency()) == "released" && !lazy.tick(false));
        auto expired = make(body);
        assert(lazy.enqueue(expired));
        expired->cancelled = true;
        assert(!lazy.tick(false) && counts->restores == 0);
        assert(expired->done.get_future().get() == 504);
        auto first = make(body), second = make(body);
        assert(lazy.enqueue(first) && lazy.enqueue(second));
        assert(!lazy.tick(true) && counts->restores == 0);
        assert(lazy.tick(false) && counts->restores == 1);
        first->cancelled = true;
        assert(lazy.tick(false) && !lazy.pending());
        assert(first->done.get_future().get() == 504 && second->done.get_future().get() == 200);
        auto long_task = make(body);
        long_task->ids.resize(2200);
        long_task->meta[0] = int(long_task->ids.size());
        assert(lazy.enqueue(long_task));
        assert(lazy.tick(false) && lazy.pending() == 1);
        idle();
        assert(lazy.tick(false) && counts->releases == 1);
        assert(long_task->done.get_future().get() == 200);
        idle();
        assert(lazy.tick(false) && counts->releases == 2);
        counts->fail_restore = true;
        auto bad = make(body);
        assert(lazy.enqueue(bad) && lazy.tick(false));
        assert(!lazy.healthy() && !lazy.pending() && bad->done.get_future().get() == 503);
        trace.clear();
    }
    // Simulate a stalled restore without timing the loader or depending on CUDA.
    for (int scenario = 0; scenario < 3; ++scenario) {
        std::promise<void> entered, resume;
        auto gate = resume.get_future().share();
        auto mock = std::make_unique<MockHead>();
        auto* counts = mock.get();
        mock->on_restore = [&]{ entered.set_value(); gate.wait(); };
        mock->fail_restore = scenario == 1;
        bool admitted = false;
        auto job = make(body);
        auto completion = job->done.get_future();
        {
            joint::Lane cold(std::move(mock), std::chrono::milliseconds(1), true,
                             [&]{ return admitted; });
            std::this_thread::sleep_for(std::chrono::milliseconds(4));
            assert(cold.tick(false));
            auto denied = make(body);
            assert(cold.enqueue(denied) && cold.tick(false));
            assert(denied->done.get_future().get() == 503 && counts->restores == 0);
            assert(cold.healthy() && std::string(cold.residency()) == "released");
            admitted = true;
            auto cancelled = make(body);
            assert(cold.enqueue(cancelled));
            assert(!cold.tick(true, true) && counts->restores == 0);
            assert(cold.tick(true, false));
            entered.get_future().wait();
            cancelled->cancelled = true;
            assert(!cold.tick(true) && !cold.runnable());
            assert(cancelled->done.get_future().get() == 504 && !cold.pending());
            assert(cold.enqueue(job) && !cold.tick(false) && !cold.runnable());
            assert(std::string(cold.residency()) == "restoring");
            resume.set_value();
            if (scenario != 2) {
                for (int i = 0; i < 1000 && cold.pending(); ++i) {
                    cold.tick(false);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                assert(!cold.pending() && counts->restores == 1);
                assert(cold.healthy() == (scenario == 0));
            }
        } // scenario 2: shutdown joins the loader and fails remaining jobs
        assert(completion.get() == (scenario == 0 ? 200 : 503));
        trace.clear();
    }
    Chat chat;
    SchedulerConfig cfg;
    cfg.pin_pcores = false;
    cfg.auxiliary_step = [&](bool active) { return lane.tick(active); };
    cfg.auxiliary_pending = [&] { return lane.pending() != 0; };
    SparklesScheduler scheduler(&chat, cfg);
    auto generate = [&](int n) {
        RequestSpec spec;
        spec.prompt_tokens = {1, 2, 3};
        spec.max_tokens = n;
        return scheduler.submit(std::move(spec));
    };
    auto long_body = body;
    // Use a repeating single-token character for a multi-tile input.
    std::string text;
    for (int i = 0; i < 1300; i++)
        text += "山";
    long_body.replace(body.find("确认"), 6, text);
    // The schema and suffix count toward the limit. Never truncate the tail.
    auto boundary = body;
    boundary.replace(body.find("确认"), 6, "");
    const auto overhead = make(boundary)->ids.size();
    std::string filler;
    for (size_t i = overhead; i < joint::context; ++i) filler += "山";
    boundary.insert(body.find("确认"), filler);
    auto full_ctx = make(boundary);
    assert(full_ctx->ids.size() == 65536 && lane.enqueue(full_ctx));
    for (int i = 0; i < 32; ++i) assert(lane.tick(false));
    assert(!lane.pending() && position == 65536 && full_ctx->done.get_future().get() == 200);
    trace.clear();
    bool overflow = false;
    try {
        boundary.insert(body.find("确认"), "山");
        make(boundary);
    } catch (const std::invalid_argument&) {
        overflow = true;
    }
    assert(overflow);
    auto long_job = make(long_body);
    JsonValue numbers;
    assert(JsonParser::parse(R"([1.00,1e3,1e-5,-0.00,0.00010,1e16,1e15,123456789012345678901])", numbers));
    assert(joint::canonical(numbers) ==
           "[1.0,1000.0,1e-05,-0.0,0.0001,1e+16,1000000000000000.0,123456789012345678901]");
    auto numeric = [&](const std::string& value) {
        auto req = body;
        req.replace(req.find("\"确认\""), 8, "{\"amount\":" + value + "}");
        return make(req);
    };
    auto decimal = numeric("1000.00"), exponent = numeric("1e3");
    assert(decimal->ids == exponent->ids && decimal->meta == exponent->meta);
#ifndef CLEF_TEST_VISION
    const auto visual = std::string(R"({"images":["data:image/png;base64,AQID"],)") + body.substr(1);
    auto photo = make(visual);
    auto text_job = make(body);
    assert(photo->ids.size() == text_job->ids.size() + 67);
    assert(photo->ids[36] == 248053 && photo->ids[37] == 248056 && photo->ids[101] == 248054);
    assert(lane.enqueue(text_job) && lane.enqueue(photo) && lane.enqueue(make(body)));
    assert(lane.tick(false) && last_batch == 1 && lane.pending() == 2);
    assert(lane.tick(false) && photo->done.get_future().get() == 200);
    assert(photo->media.empty());
    assert(lane.tick(false) && trace == "SLS");
    auto pair = make(std::string(R"({"images":["data:image/png;base64,AQID","data:image/png;base64,BAUG"],)") + body.substr(1));
    assert(pair->ids.size() == photo->ids.size() + 66 && pair->ids[102] == 248053);
    assert(lane.enqueue(pair) && lane.tick(false) && pair->done.get_future().get() == 200);
    assert(pair->media.empty());
    auto abandoned = make(visual);
    assert(lane.enqueue(abandoned));
    abandoned->cancelled = true;
    lane.tick(true, true);
    assert(abandoned->media.empty() && abandoned->done.get_future().get() == 504);
    auto alias = body;
    alias.replace(alias.find(joint::model), std::strlen(joint::model), joint::workers_model);
    auto w = make(alias);
    assert(w->ids == text_job->ids && w->meta == text_job->meta);
    std::fill(w->scores.begin(), w->scores.end(), 0.f);
    assert(w->response().find(R"("confidence":0,)") != std::string::npos);
    w->scores[0] = std::log(3.f);
    assert(w->response().find(R"("confidence":0.25,)") != std::string::npos);
    w->scores[0] = 0;
    w->model_name = joint::model;
    assert(w->response().find(R"("confidence":0.5,)") != std::string::npos);
    trace.clear();
#endif
    {
        auto deferred = make(body);
        auto response = deferred->done.get_future();
        assert(lane.enqueue(deferred));
        assert(!lane.tick(true, true) && lane.pending() == 1 && trace.empty());
        assert(lane.tick(false, true) && response.get() == 200);
        trace.clear();
        auto cancelled = make(long_body);
        assert(lane.enqueue(cancelled));
        assert(!lane.tick(true, true));
        cancelled->cancelled = true;
        lane.tick(true, true);
        assert(!lane.pending() && cancelled->done.get_future().get() == 504 && trace.empty());
    }
    assert(long_job->ids.size() > 1024);
    auto answer = long_job->done.get_future();
    auto generation = generate(10);
    assert(lane.enqueue(long_job));
    int limit = 32;
    while (scheduler.has_pending_work()) {
        assert(--limit > 0);
        scheduler.step_once();
    }
    assert(generation->done && answer.get() == 200 && trace.find("PLDLDL") == 0);
    std::cout << "long and generation: " << trace << "\n";
    trace.clear();
    auto first = make(body), second = make(body);
    assert(lane.enqueue(first) && lane.enqueue(second));
    scheduler.step_once();
    assert(last_batch == 2 && !lane.pending() && first->scores[0] != second->scores[0]);
    auto cancelled = make(long_body);
    assert(lane.enqueue(cancelled));
    lane.tick(true);
    cancelled->cancelled = true;
    lane.tick(true);
    assert(cancelled->done.get_future().get() == 504);
    assert(lane.enqueue(make(long_body)));
    lane.tick(true);
    assert(position == 256);
    while (lane.pending())
        lane.tick(false);
    std::vector<joint::Task> waiting;
    for (int i = 0; i < 8; i++) {
        waiting.push_back(make(body));
        assert(lane.enqueue(waiting.back()));
    }
    assert(!lane.enqueue(make(body)));
    waiting.back()->cancelled = true;
    auto replacement = make(body);
    assert(lane.enqueue(replacement));
    assert(waiting.back()->done.get_future().get() == 504 && lane.pending() == 8);
    replacement->cancelled = true;
    for (auto& j : waiting)
        j->cancelled = true;
    trace.clear();
    scheduler.step_once();
    assert(trace.empty() && !lane.pending());
    ServerContext ctx{};
    ctx.scheduler = &scheduler;
    auto wire_status = [&](const std::string& wire, int expected) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(write(fd[1], wire.data(), wire.size()) == ssize_t(wire.size()));
        shutdown(fd[1], SHUT_WR);
        assert(!handle_client(fd[0], &ctx, [](int) {}));
        close(fd[0]);
        char buf[2048];
        auto n = read(fd[1], buf, sizeof buf);
        assert(n > 0);
        close(fd[1]);
        std::string response(buf, n);
        assert(response.find("HTTP/1.1 " + std::to_string(expected)) == 0);
        return response;
    };
    std::string path = " /v1/systemone HTTP/1.1\r\n";
    assert(wire_status("OPTIONS" + path + "\r\n", 204).find("X-Timeout-Ms") != std::string::npos);
    wire_status("POST" + path + "X-Timeout-Ms: 1\r\nX-Timeout-Ms: 5000\r\n\r\n", 400);
    wire_status("POST" + path + "Content-Type: text/plain\r\nContent-Type: application/json\r\n\r\n", 400);
    wire_status("POST" + path + "Content-Length: 2097153\r\n\r\n", 413);
    wire_status("POST" + path + "Transfer-Encoding: chunked\r\n\r\n200001\r\n", 413);
    post(ctx, body, 404);
    ctx.decisions = &lane;
    // A full queue must reject before doing schema and image work.
    std::vector<joint::Task> full;
    for (int i = 0; i < 8; ++i) {
        auto j = lane.submit(body, joint::Clock::now() + std::chrono::seconds(10));
        assert(j);
        full.push_back(j);
    }
    post(ctx, "{}", 429);
    for (auto& j : full) j->cancelled = true;
    scheduler.step_once();
    assert(!lane.pending());
    for (int i = 0; i < 9; ++i) post(ctx, "{}", 400);
    post(ctx, body, 504, 1); // no worker yet
    scheduler.step_once();
    assert(trace.empty());
    scheduler.start();
    assert(post(ctx, body, 400, 5000, "/v1/chat/completions").find("only supports") != std::string::npos);
    post(ctx, "{}", 400);
    auto hosted = body;
    hosted.replace(hosted.find(joint::model), std::strlen(joint::model), joint::workers_model);
    post(ctx, hosted, 400, 5000, "/v1/chat/completions");
    assert(post(ctx, hosted, 200).find(R"("model":"clef-2")") != std::string::npos);
    std::string many = R"({"images":[)";
    for (int i = 0; i < 33; ++i) {
        if (i) many += ",";
        many += R"("data:image/png;base64,AQID")";
    }
    post(ctx, many + "]," + body.substr(1), 400);
    for (auto media : {R"("images":null)", R"("images":["https://invalid.example/a.png"])",
                       R"("images":["a","b"])", R"("videos":["test"])"})
        post(ctx, std::string("{") + media + "," + body.substr(1), 400);
    post(ctx, body, 400, 60001);
    post(ctx, body, 400, 5000, "/v1/completions");
    post(ctx, body, 400, 5000, "/v1/responses");
    post(ctx, body, 400, 5000, "/v1/messages");
    post(ctx, body, 400, 5000, "/v1/messages/count_tokens");
    post(ctx, body, 400, 0);
    post(ctx, "{\"state\":null," + body.substr(1), 400);
    bool too_large = false;
    try {
        make(std::string(joint::text_limit + 1, 'x'));
    } catch (const joint::TooLarge&) {
        too_large = true;
    }
    assert(too_large);
    JsonValue obj;
    auto result = post(ctx, body, 200);
    assert(JsonParser::parse(result, obj));
    auto answers = obj.get("answers");
    assert(answers && answers->get("a")->str_or("choice", "") == "z");
    assert(answers->get("b")->get("noul")->nval > .8 && answers->get("c")->get("legend"));
    assert(obj.get("usage")->get("output_tokens")->nval == 0);
    // Concurrent HTTP producers share a tokenizer and a single scheduler.
    std::vector<std::future<std::string>> clients;
    for (int i = 0; i < 8; ++i)
        clients.emplace_back(std::async(std::launch::async, [&] { return post(ctx, body, 200); }));
    for (auto& client : clients) {
        JsonValue reply;
        assert(JsonParser::parse(client.get(), reply));
        assert(reply.get("answers") && reply.get("usage")->get("output_tokens")->nval == 0);
    }
    scheduler.stop();
    for (bool long_first : {false, true}) {
        joint::Lane broken(std::make_unique<MockHead>());
        auto a = make(long_first ? long_body : body);
        auto b = make(body), c = make(long_body);
        assert(broken.enqueue(a) && broken.enqueue(b) && broken.enqueue(c));
        throw_error = true;
        assert(broken.tick(false));
        throw_error = false;
        assert(!broken.healthy() && broken.pending() == 0 && !broken.enqueue(make(body)));
        assert(a->done.get_future().get() == 500);
        assert(b->done.get_future().get() == (long_first ? 503 : 500));
        assert(c->done.get_future().get() == 503);
    }
    auto active = make(long_body), queued = make(body);
    {
        joint::Lane stopping(std::make_unique<MockHead>());
        assert(stopping.enqueue(active) && stopping.enqueue(queued));
        assert(stopping.tick(true) && stopping.pending() == 2);
    }
    assert(active->done.get_future().get() == 503 && queued->done.get_future().get() == 503);
    inject_error = true;
    auto failure = make(body);
    auto backlog = make(long_body);
    assert(lane.enqueue(failure) && lane.enqueue(backlog));
    lane.tick(false);
    assert(!lane.pending() && backlog->done.get_future().get() == 503);
    scheduler.start();
    auto surviving = generate(3);
    for (int i = 0; i < 1000 && !surviving->done; ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    scheduler.stop();
    assert(!surviving->rejected && surviving->done && chat.pos >= 3);
    assert(failure->done.get_future().get() == 500 && !lane.healthy() && !lane.enqueue(make(body)));
    std::cout << "HTTP, microbatch, admission, timeout, cancellation, failure: OK\n";
}
