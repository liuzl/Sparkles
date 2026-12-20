#pragma once

#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

namespace qwen4 {
// On partial launch failure, signal existing workers and join before the
// caller drains its streams and frees buffers. Destroying a joinable
// std::thread while unwinding would terminate the serving process.
template <class Worker, class Start>
void load_workers(std::size_t count, std::atomic<bool>& failed, Worker worker, Start start) {
    std::vector<std::thread> threads;
    try {
        threads.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (failed.load(std::memory_order_relaxed)) break;
            threads.push_back(start([&, i] {
                try {
                    worker(i);
                } catch (...) {
                    failed.store(true, std::memory_order_relaxed);
                }
            }));
        }
    } catch (...) {
        failed.store(true, std::memory_order_relaxed);
    }
    for (auto& thread : threads) thread.join();
}

template <class Worker>
void load_workers(std::size_t count, std::atomic<bool>& failed, Worker worker) {
    load_workers(count, failed, worker, [](auto work) { return std::thread(work); });
}
} // namespace qwen4
