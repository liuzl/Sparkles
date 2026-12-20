#pragma once
#include "clef_schema.h"
#include <atomic>
#include <chrono>
#include <deque>
#include <future>
#include <functional>
#include <memory>
#include <mutex>

#include "clef_head.h"
#include "core/sparkles_cpu_affinity.h"

namespace joint {
using Clock = std::chrono::steady_clock;
struct Job : Input {
    Clock::time_point deadline;
    std::atomic<bool> cancelled{false};
    std::promise<int> done;
    int offset = 0;
    bool expired() const { return cancelled.load() || Clock::now() >= deadline; }
};
using Task = std::shared_ptr<Job>;

// Only the scheduler worker touches engine state. HTTP workers only tokenize
// and enqueue. The shared task owns all buffers until GPU completion.
class Lane {
    std::unique_ptr<Head> head;
    std::mutex mu;
    std::deque<Task> waiting;
    Task current;
    std::atomic<int> count{0};
    int preparing = 0; // guarded by mu, not visible as runnable GPU work
    std::atomic<bool> failed{false};

    enum class State { resident, releasing, released, restoring };
    std::atomic<State> state{State::resident};
    const std::chrono::milliseconds idle_limit;
    Clock::time_point last_use = Clock::now(); // GPU owner only

    const bool async_restore;
    const std::vector<int> loader_cpus;
    const std::function<bool()> allow_restore;
    std::future<void> loading; // only the scheduler starts and reaps the loader
    Clock::time_point started;

    void restored() {
        last_use = Clock::now();
        state = State::resident;
        std::fprintf(stderr, "[Clef-2] restored in %.2f ms\n",
                     std::chrono::duration<double, std::milli>(last_use - started).count());
    }

    bool poll_restore() {
        if (loading.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            loading.get(); // publish all device pointers, propagate errors to tick
            restored();
            return true;
        }
        std::lock_guard<std::mutex> lock(mu);
        prune_locked();
        return false;
    }

    bool release_if_idle(bool chat) {
        if (!idle_limit.count() || chat || failed || state != State::resident ||
            Clock::now() - last_use < idle_limit)
            return false;
        {
            std::lock_guard<std::mutex> lock(mu);
            if (count || preparing || current || !waiting.empty())
                return false;
            state = State::releasing;
        }
        // New requests may enqueue here. They cannot run until the next tick.
        const auto start = Clock::now();
        head->release_device();
        state = State::released;
        std::fprintf(stderr, "[Clef-2] released in %.2f ms\n",
                     std::chrono::duration<double, std::milli>(Clock::now() - start).count());
        return true;
    }

    void finish(Task& job, int status) {
        // HTTP writers can outlive the queue slot. Drop patch buffers
        // before admitting another request, also on cancellation/failure.
        job->media.clear();
        count--;
        job->done.set_value(job->expired() ? 504 : status);
        job.reset();
    }

    // Deadlines need not follow FIFO order. Only the scheduler may change
    // current, but any producer can reclaim expired waiting slots under mu.
    void prune_locked() {
        for (auto it = waiting.begin(); it != waiting.end();) {
            if ((*it)->expired()) {
                finish(*it, 504);
                it = waiting.erase(it);
            } else {
                ++it;
            }
        }
    }

    bool advance(bool chat, bool idle_only, std::vector<Task>& pack) {
        {
            std::lock_guard<std::mutex> lock(mu);
            prune_locked();
            if (chat && idle_only) {
                if (current && current->expired())
                    finish(current, 504);
                return false;
            }
            if (!current) {
                if (waiting.empty())
                    return false;
                current = waiting.front();
                waiting.pop_front();
            }
            if (current->expired() || failed) {
                finish(current, 503);
                return true;
            }
            size_t n = current->ids.size();
            if (n <= short_context && current->media.empty()) {
                pack.reserve(6);
                pack.push_back(std::move(current));
                // Never wait to fill a batch or combine different precision regimes.
                while (!chat && !waiting.empty() && pack.size() < 6) {
                    size_t m = waiting.front()->ids.size();
                    size_t first = pack.front()->ids.size();
                    if (!waiting.front()->media.empty() || waiting.front()->expired() || first < 128 || m < 128 || m > short_context ||
                        (first < 384) != (m < 384) || n + m > 2032)
                        break;
                    n += m;
                    pack.push_back(waiting.front());
                    waiting.pop_front();
                }
            }
        }
        if (current) {
            auto& j = *current;
            const int n = j.ids.size(), end = std::min((n + 255) & ~255, j.offset + (chat ? 256 : 2048));
            // parse() expects a batch header even for a single resumed record.
            std::vector<int> meta{1};
            meta.insert(meta.end(), j.meta.begin(), j.meta.end());
            if (head->slice(j.ids.data(), n, meta.data(), meta.size(), j.scores.data(), j.scores.size(),
                            j.offset, end, j.media))
                failed = true;
            j.offset = end;
            if (failed || end >= n || j.expired())
                finish(current, failed ? 500 : 200);
            return true;
        }
        std::vector<int> ids, meta{int(pack.size())};
        size_t total = 0;
        for (auto& j : pack) {
            ids.insert(ids.end(), j->ids.begin(), j->ids.end());
            meta.insert(meta.end(), j->meta.begin(), j->meta.end());
            total += j->scores.size();
        }
        std::vector<float> scores(total);
        if (head->run(ids.data(), ids.size(), meta.data(), meta.size(), scores.data(), scores.size()))
            failed = true;
        auto src = scores.begin();
        for (auto& j : pack) {
            std::copy_n(src, j->scores.size(), j->scores.begin());
            src += j->scores.size();
            finish(j, failed ? 500 : 200);
        }
        return true;
    }

  public:
    explicit Lane(std::unique_ptr<Head> p, std::chrono::milliseconds limit = {},
                  bool background = false, std::function<bool()> admission = {},
                  std::vector<int> cpus = {})
        : head(std::move(p)), idle_limit(limit), async_restore(background),
          loader_cpus(std::move(cpus)), allow_restore(std::move(admission)) {}
    const char* residency() const {
        if (failed) return "failed";
        switch (state.load()) {
            case State::released: return "released";
            case State::releasing: return "releasing";
            case State::restoring: return "restoring";
            default: return "resident";
        }
    }
    Lane(const Lane&) = delete;
    ~Lane() {
        // The generation backend owns borrowed weights until after Lane destruction.
        if (loading.valid()) loading.wait();
        if (current)
            finish(current, 503);
        for (auto& j : waiting)
            finish(j, 503);
    }
    Task prepare(const string& body, Clock::time_point deadline) {
        auto job = std::make_shared<Job>();
        job->deadline = deadline;
        job->prepare(body, *head);
        return job;
    }
    // Reserve capacity before parsing. A visual request can retain
    // 96 MiB of patches, and the server may have 64 concurrent HTTP workers.
    Task submit(const string& body, Clock::time_point deadline) {
        {
            std::lock_guard<std::mutex> lock(mu);
            prune_locked();
            if (failed || count + preparing >= 8 || Clock::now() >= deadline)
                return {};
            ++preparing;
        }
        Task job;
        try {
            job = prepare(body, deadline);
        } catch (...) {
            std::lock_guard<std::mutex> lock(mu);
            --preparing;
            throw;
        }
        std::lock_guard<std::mutex> lock(mu);
        --preparing;
        if (failed || job->expired())
            return {};
        waiting.push_back(job);
        ++count;
        return job;
    }

    bool enqueue(const Task& job) {
        std::lock_guard<std::mutex> lock(mu);
        if (count + preparing >= 8) prune_locked();
        if (failed || count + preparing >= 8 || job->expired())
            return false;
        waiting.push_back(job);
        count++;
        return true;
    }
    bool warmup() try {
        for (bool buy : {false, true}) {
            string text = buy ? "请立即下单，确认购买这张票。" : "帮我订票。算了，先别订，只看价格。";
            string body =
                R"({"model":"clef-2-q4gb10","state":)" + json_escape(text) +
                R"(,"questions":{"action":{"type":"choice","instructions":"用户最后希望做什么？","criteria":{"query":"只查询价格","book":"确认订票","other":"其他"}},"authorized":{"type":"noul","instructions":"是否授权立即下单？"},"urgency":{"type":"score","criteria":["低","中","高"]}}})";
            auto task = prepare(body, Clock::now() + std::chrono::seconds(30));
            auto status = task->done.get_future();
            if (!enqueue(task) || !tick(false) || status.get() != 200)
                return false;
            JsonValue decoded;
            if (!sparkles::JsonParser::parse(task->response(), decoded))
                return false;
            auto a = decoded.get("answers");
            if (!a || !a->get("action") || a->get("action")->str_or("choice", "") != (buy ? "book" : "query"))
                return false;
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
    bool vision() const { return head->vision(); }
    bool healthy() const { return !failed; }
    int pending() const { return count.load(); }
    // During I/O the scheduler polls on its ordinary 5 ms idle timer. Don't
    // spin on queued decisions or block a new generation request.
    bool restoring() const { return state.load() == State::restoring; }
    bool runnable() const { return pending() && state != State::restoring; }
    bool tick(bool chat, bool idle_only = false) {
        // Keep ownership outside advance so an exception cannot strand a
        // dequeued batch or escape the shared generation worker.
        std::vector<Task> pack;
        try {
            if (loading.valid())
                return poll_restore();
            if (!pending())
                return release_if_idle(chat);
            if (state == State::released) {
                {
                    std::lock_guard<std::mutex> lock(mu);
                    prune_locked();
                    // Only an interleaved background restore may overlap generation.
                    // Waiting for an idle tick here starves decisions under steady load.
                    if (!pending() || (chat && (idle_only || !async_restore)) || failed)
                        return false;
                    if (allow_restore && !allow_restore()) {
                        // No allocations yet. Reject this queue but keep the lane
                        // cold and retryable when memory pressure subsides.
                        for (auto& job : waiting)
                            finish(job, 503);
                        waiting.clear();
                        std::fprintf(stderr, "[Clef-2] restore denied: insufficient memory\n");
                        return true;
                    }
                    state = State::restoring;
                }
                started = Clock::now();
                if (async_restore) {
                    loading = std::async(std::launch::async, [this] {
                        // The loader inherits the scheduler's single core. Give it
                        // the non-scheduler P-cores before it spawns copy workers.
                        if (!loader_cpus.empty() && !sparkles::pin_current_thread_to_cpus(loader_cpus))
                            std::fprintf(stderr, "[Clef-2] loader affinity unavailable\n");
                        head->restore_device();
                    });
                } else {
                    head->restore_device();
                    restored();
                }
                // Recheck deadlines after I/O and give queued chat a turn.
                return true;
            }
            bool progressed = advance(chat, idle_only, pack);
            if (progressed && idle_limit.count())
                last_use = Clock::now();
            if (!failed)
                return progressed;
        } catch (...) {
            failed = true;
        }
        std::lock_guard<std::mutex> lock(mu);
        if (current)
            finish(current, 500);
        for (auto& j : pack)
            if (j)
                finish(j, 500);
        for (auto& j : waiting)
            finish(j, 503);
        waiting.clear();
        return true;
    }
};
} // namespace joint
