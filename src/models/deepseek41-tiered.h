#pragma once

// Tiered tail experts for the DeepSeek-V4.1 384 GGUF (design: deepseek-v4.1-flash-reap-thor docs/gguf/G384_TIERED.md).
//
// Each layer keeps its 312 resident experts and a cache of k slots for the 72 tail experts. After a graph compute the
// unmasked top-k ids of each layer (graph outputs) go through the LRU policy; misses are read from the GGUF by fetch
// threads into a bounded staging ring and written into the cache with ggml_backend_tensor_set before the next compute.
// The router masks tail experts that are not in the cache (selection bias -INF). Output depends only on the request
// history, never on I/O timing (strict clock, one forward of delay, as the CUDA engine's ASYNC lazy fill).
//
// Environment: LLAMA_TIERED_IO_THREADS (8), LLAMA_TIERED_STAGING_MB (256), LLAMA_TIERED_STATS=path (JSON line at exit).

#include "ggml.h"
#include "ggml-backend.h"

#include "deepseek41-pread.h"
#include "deepseek41-tiered-policy.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct deepseek41_tiered {
    static constexpr int N_PROJ = 3;   // gate (w1), up (w3), down (w2)

    struct job {
        int li = 0, row = 0, slot = 0;
        uint8_t * buf = nullptr;
        bool done = false;
        std::string err;
    };

    struct layer {
        int il   = -1;
        int pool = -1;                         // index of the tail pool in the layer's pool list
        int lo   = 0;                          // first tail row (= resident count)
        int n_tail = 0;
        ggml_tensor * cache[N_PROJ] = {};      // [.., .., k] slot cache (null when k == 0)
        uint64_t off[N_PROJ]  = {};            // file offset of the tail tensor
        size_t   part[N_PROJ] = {};            // bytes of one expert slice
        int file = 0;                          // index into files
        bool direct = false;                   // all offsets and sizes 4 KiB aligned and the direct fd is open
        deepseek41_tiered_lru lru;
        std::vector<std::shared_ptr<job>> pending;   // fetches of the last plan, commit order
    };

    int k = 0;
    bool fixed = false;                        // k == n_tail: every tail expert cached at load, never changes
    int n_expert = 0;
    std::vector<layer> layers;                 // tiered layers, ascending il
    std::vector<int> layer_of;                 // [n_layer] index into layers or -1

    std::vector<deepseek41_pfile> files_direct, files_buf;

    // cache tensors live in contexts/buffers owned here, one per buffer type
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    ~deepseek41_tiered() {
        stop();
        if (!layers.empty()) {
            const std::string js = stats_json();
            fprintf(stderr, "deepseek41_tiered: %s\n", js.c_str());
            if (const char * p = getenv("LLAMA_TIERED_STATS")) {
                if (FILE * f = fopen(p, "a")) {
                    fprintf(f, "%s\n", js.c_str());
                    fclose(f);
                }
            }
        }
        for (auto * b : bufs) {
            ggml_backend_buffer_free(b);
        }
        for (auto * c : ctxs) {
            ggml_free(c);
        }
    }

    int find(int il) const { return il >= 0 && il < (int) layer_of.size() ? layer_of[il] : -1; }

    // ------------------------------------------------------------------ I/O
    void open_files(const std::vector<std::string> & paths) {
        files_direct.resize(paths.size());
        files_buf.resize(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            if (paths[i].empty()) {
                continue;
            }
            files_buf[i].open(paths[i], false);
            try {
                files_direct[i].open(paths[i], true);
                if (!files_direct[i].direct) {
                    files_direct[i].close();
                }
            } catch (const std::exception &) {
                files_direct[i].close();
            }
        }
    }

    size_t rec_bytes(const layer & ly) const { return ly.part[0] + ly.part[1] + ly.part[2]; }

    void start(int n_threads, size_t staging_bytes) {
        size_t rec = 0;
        for (const auto & ly : layers) {
            rec = std::max(rec, rec_bytes(ly));
        }
        if (rec == 0 || k == 0 || fixed) {
            return;
        }
        rec_alloc = (rec + 4095) / 4096 * 4096;
        const size_t n_buf = std::max<size_t>(1, staging_bytes / rec_alloc);
        for (size_t i = 0; i < n_buf; ++i) {
            void * p = deepseek41_aligned_alloc(4096, rec_alloc);
            if (p == nullptr) {
                throw std::runtime_error("tiered: staging alloc failed");
            }
            ring_all.push_back((uint8_t *) p);
            ring_free.push_back((uint8_t *) p);
        }
        for (int t = 0; t < n_threads; ++t) {
            workers.emplace_back([this] { run(); });
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> g(mu);
            stopping = true;
        }
        cv.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
        workers.clear();
        for (auto * p : ring_all) {
            deepseek41_aligned_free(p);
        }
        ring_all.clear();
        ring_free.clear();
    }

    // synchronous read of tail expert j of layer li into buf (load-time warm fill and the worker path)
    void read_expert(const layer & ly, int j, uint8_t * buf) const {
        size_t o = 0;
        for (int p = 0; p < N_PROJ; ++p) {
            const uint64_t at = ly.off[p] + (uint64_t) j * ly.part[p];
            const deepseek41_pfile & f = ly.direct && files_direct[ly.file].fd >= 0 ? files_direct[ly.file] : files_buf[ly.file];
            f.pread_full(buf + o, ly.part[p], at);
            o += ly.part[p];
        }
    }

    void upload(const layer & ly, int slot, const uint8_t * buf) const {
        size_t o = 0;
        for (int p = 0; p < N_PROJ; ++p) {
            ggml_backend_tensor_set(ly.cache[p], buf + o, (size_t) slot * ly.part[p], ly.part[p]);
            o += ly.part[p];
        }
    }

    // k == n_tail: slot j = tail expert j, filled once
    void warm_fill_all() {
        size_t rec = 0;
        for (const auto & ly : layers) {
            rec = std::max(rec, rec_bytes(ly));
        }
        uint8_t * buf = (uint8_t *) deepseek41_aligned_alloc(4096, (rec + 4095) / 4096 * 4096);
        if (buf == nullptr) {
            throw std::runtime_error("tiered: warm fill alloc failed");
        }
        try {
            for (auto & ly : layers) {
                for (int j = 0; j < ly.n_tail; ++j) {
                    read_expert(ly, j, buf);
                    upload(ly, j, buf);
                }
            }
        } catch (...) {
            deepseek41_aligned_free(buf);
            throw;
        }
        deepseek41_aligned_free(buf);
        bytes_read += (long) (rec * layers.size() * (size_t) layers[0].n_tail);
    }

    // ------------------------------------------------------------------ per forward
    // after a compute: req = [R, topk] unmasked ids of layer li
    void plan(int li, const int32_t * req, int R, int topk) {
        layer & ly = layers[li];
        fetch_tmp.clear();
        evict_tmp.clear();
        ly.lru.on_forward(req, R, topk, fetch_tmp, evict_tmp);
        if (fetch_tmp.empty()) {
            return;
        }
        std::lock_guard<std::mutex> g(mu);
        for (const auto & f : fetch_tmp) {
            auto jb = std::make_shared<job>();
            jb->li = li; jb->row = f.row; jb->slot = f.slot;
            ly.pending.push_back(jb);
            queue.push_back(jb);
        }
        cv.notify_all();
    }

    // before a compute: land every pending fetch, in plan order
    void commit() {
        const auto t0 = std::chrono::steady_clock::now();
        bool any = false;
        for (auto & ly : layers) {
            for (auto & jb : ly.pending) {
                any = true;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    dcv.wait(lk, [&] { return jb->done; });
                }
                if (!jb->err.empty()) {
                    throw std::runtime_error("tiered: " + jb->err);
                }
                upload(ly, jb->slot, jb->buf);
                {
                    std::lock_guard<std::mutex> g(mu);
                    ring_free.push_back(jb->buf);
                    jb->buf = nullptr;
                }
                cv.notify_all();
            }
            ly.pending.clear();
        }
        if (any) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            commit_ms.push_back(ms);
        }
        ++forwards;
    }

    // host values of the graph inputs of layer li: mask [n_expert] (0 or -INF), slot map [n_expert]
    void fill_inputs(int li, float * mask, float * slot_map) const {
        const layer & ly = layers[li];
        for (int e = 0; e < n_expert; ++e) {
            const int s = e >= ly.lo ? ly.lru.slot_of(e) : 0;
            if (mask) {
                mask[e] = e >= ly.lo && s < 0 ? -INFINITY : 0.0f;
            }
            if (slot_map) {
                slot_map[e] = s < 0 ? 0.0f : (float) s;
            }
        }
    }

    // ------------------------------------------------------------------ telemetry
    long forwards = 0;
    std::atomic<long> bytes_read{0};
    std::atomic<long> read_us{0};
    std::vector<double> commit_ms;

    std::string stats_json() const {
        long rows = 0, req = 0, hits = 0, fetches = 0, ev = 0, tr = 0;
        for (const auto & ly : layers) {
            rows += ly.lru.rows; req += ly.lru.req_tail; hits += ly.lru.hits;
            fetches += ly.lru.fetches; ev += ly.lru.evictions; tr += ly.lru.trimmed;
        }
        std::vector<double> c = commit_ms;
        std::sort(c.begin(), c.end());
        auto pct = [&](double q) { return c.empty() ? 0.0 : c[std::min(c.size() - 1, (size_t) (q * (double) c.size()))]; };
        double sum = 0;
        for (double v : c) {
            sum += v;
        }
        char b[1024];
        snprintf(b, sizeof(b),
                 "{\"k\": %d, \"fixed\": %s, \"layers\": %zu, \"forwards\": %ld, \"rows_layer_sum\": %ld, \"req_tail\": %ld, "
                 "\"hits\": %ld, \"fetches\": %ld, \"evictions\": %ld, \"trimmed\": %ld, \"bytes_read\": %ld, \"read_ms\": %.1f, "
                 "\"commit_ms_sum\": %.1f, \"commit_ms_p50\": %.3f, \"commit_ms_p99\": %.3f, \"commits_with_io\": %zu}",
                 k, fixed ? "true" : "false", layers.size(), forwards, rows, req, hits, fetches, ev, tr, bytes_read.load(),
                 read_us.load() / 1e3, sum, pct(0.5), pct(0.99), c.size());
        return b;
    }

private:
    std::mutex mu;
    std::condition_variable cv, dcv;
    std::deque<std::shared_ptr<job>> queue;
    std::vector<uint8_t *> ring_all, ring_free;
    size_t rec_alloc = 0;
    bool stopping = false;
    std::vector<std::thread> workers;
    std::vector<deepseek41_tiered_lru::fetch> fetch_tmp;
    std::vector<int> evict_tmp;

    void run() {
        for (;;) {
            std::shared_ptr<job> jb;
            {
                std::unique_lock<std::mutex> lk(mu);
                // a job and its buffer are taken together, in queue order: the oldest unfinished job always has a
                // buffer, so the in-order commit cannot deadlock on the bounded ring
                cv.wait(lk, [&] { return stopping || (!queue.empty() && !ring_free.empty()); });
                if (stopping) {
                    return;
                }
                jb = queue.front();
                queue.pop_front();
                jb->buf = ring_free.back();
                ring_free.pop_back();
            }
            const auto t0 = std::chrono::steady_clock::now();
            std::string err;
            try {
                read_expert(layers[jb->li], jb->row - layers[jb->li].lo, jb->buf);
            } catch (const std::exception & e) {
                err = e.what();
            }
            read_us += (long) std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            bytes_read += (long) rec_bytes(layers[jb->li]);
            {
                std::lock_guard<std::mutex> g(mu);
                jb->err = err;
                jb->done = true;
            }
            dcv.notify_all();
        }
    }
};
