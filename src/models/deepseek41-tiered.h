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
//
// Merged span (LLAMA_TIERED_SPAN=merge, see llama_model_deepseek41::setup_tiered): a layer whose pool before the tail
// has the tail's ggml types is served as ONE tiered span [lo_prev, n_expert): the previous pool is not loaded, its
// experts come from the GGUF like tail experts (a second source tensor per projection), the cache has its own k, and
// it starts warm with the previous pool's experts. Each expert is read from exactly one source slice, so the cached
// bytes are the bytes the resident pool would have held.
//
// Miss handling (LLAMA_TIERED_MISS): "fetch" (default) is exact, "mask" is the older lossy scheme above (absent rows
// leave the router's top-k, one forward of delay; faster, but output departs from the full model). "fetch": the router is untouched, and a CPU custom op between each tiered layer's top-k
// and its experts (fetch_sync) reads every missing selected row through the fetch threads, writes it into a cache slot
// (evicting LRU rows this ubatch does not need) and returns the slot map. When one layer of one ubatch needs more
// distinct rows than k, the excess goes to a shared per-ubatch overflow cache (n_ovf slots, one per buffer type, reused
// by every layer: layers run in order and the custom op of layer L+1 runs only after the GPU finished layer L).

#include "ggml.h"
#include "ggml-backend.h"

#include "deepseek41-pread.h"
#include "deepseek41-tiered-policy.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
        bool ovf = false;                      // fetch mode: slot of the overflow cache, not of the layer cache
        uint8_t * buf = nullptr;
        bool done = false;
        std::string err;
    };

    // one source tensor set of a tiered span (the tail pool, plus the previous pool when merged)
    struct source {
        int lo = 0;                            // first span-local row of this source
        int n  = 0;                            // experts in this source
        uint64_t off[N_PROJ] = {};             // file offset of the source tensor of each projection
        int file[N_PROJ] = {};                 // index into files, per projection
        bool direct = false;                   // all offsets and sizes 4 KiB aligned (direct fd used when open)
    };

    struct layer {
        int il   = -1;
        int pool = -1;                         // index of the tiered pool in the layer's (final) pool list
        int lo   = 0;                          // first tiered row (= resident count)
        int n_tail = 0;                        // rows in the tiered span
        int k = 0;                             // cache slots of this layer
        bool merged = false;                   // the span includes the previous pool (LLAMA_TIERED_SPAN=merge)
        ggml_tensor * cache[N_PROJ] = {};      // [.., .., k] slot cache (null when k == 0)
        size_t   part[N_PROJ] = {};            // bytes of one expert slice (equal in every source)
        std::vector<source>  srcs;             // ascending lo, covering [0, n_tail)
        std::vector<uint8_t> src_of;           // [n_tail] span-local row -> index into srcs
        deepseek41_tiered_lru lru;
        std::vector<std::shared_ptr<job>> pending;   // fetches of the last plan, commit order
        ggml_tensor * ovf[N_PROJ] = {};        // fetch mode: shared overflow cache [.., .., n_ovf] (null when n_ovf == 0)
        struct deepseek41_tiered * rt = nullptr;   // owner (custom op user data is the layer)
        int li = -1;                           // index of this layer in layers
    };

    int k = 0;                                 // max cache slots over the tiered layers (0: no layer caches)
    bool fixed = false;                        // every layer k == n_tail: every tiered expert cached at load, never changes
    int n_expert = 0;
    bool miss_fetch = false;                   // LLAMA_TIERED_MISS=fetch
    int  n_ovf = 0;                            // fetch mode: overflow slots (0: none)
    std::vector<layer> layers;                 // tiered layers, ascending il
    std::vector<int> layer_of;                 // [n_layer] index into layers or -1

    std::vector<deepseek41_pfile> files_direct, files_buf;

    // cache tensors live in contexts/buffers owned here, one per buffer type
    std::vector<ggml_context *> ctxs;
    std::vector<ggml_backend_buffer_t> bufs;

    ~deepseek41_tiered() {
        stop();
        if (dump_f) {
            fclose(dump_f);
        }
        if (verify > 0) {
            fprintf(stderr, "deepseek41_tiered: VERIFY level %d: %ld checks, %ld mismatches\n", verify, verify_checked, verify_bad);
        }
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

    // synchronous read of span-local expert j of layer li into buf (load-time warm fill and the worker path):
    // slice (j - src.lo) of the source tensor that holds row j, for each projection
    void read_expert(const layer & ly, int j, uint8_t * buf) const {
        const source & sr = ly.srcs[ly.src_of[j]];
        const uint64_t jl = (uint64_t) (j - sr.lo);
        size_t o = 0;
        for (int p = 0; p < N_PROJ; ++p) {
            const int fi = sr.file[p];
            const deepseek41_pfile & f = sr.direct && files_direct[fi].fd >= 0 ? files_direct[fi] : files_buf[fi];
            const uint64_t at = sr.off[p] + jl * ly.part[p];
            f.pread_full(buf + o, ly.part[p], at);
            o += ly.part[p];
        }
    }

    void upload(const layer & ly, int slot, const uint8_t * buf, bool ovf = false) const {
        size_t o = 0;
        for (int p = 0; p < N_PROJ; ++p) {
            ggml_backend_tensor_set(ovf ? ly.ovf[p] : ly.cache[p], buf + o, (size_t) slot * ly.part[p], ly.part[p]);
            o += ly.part[p];
        }
    }

    // ------------------------------------------------------------------ LLAMA_TIERED_VERIFY (debug, default 0)
    // 1: after each upload, read the slot back and compare it with a buffered file read of the expert; before the first
    //    forward, compare sampled experts of each resident pool of the tiered layers with the file at offs + j * slice.
    // 2: also re-check every requested row and slot uniqueness on every fetch-mode forward. Logs and counts only.
    struct rcheck {
        int il = -1, q = -1, n = 0;
        const ggml_tensor * t[N_PROJ] = {};
        uint64_t off[N_PROJ] = {};
        int file[N_PROJ] = {};
        size_t part[N_PROJ] = {};
    };
    int verify = 0;
    long verify_checked = 0, verify_bad = 0;
    std::vector<rcheck> rchecks;
    bool rchecks_done = false;

    bool verify_cmp(const std::vector<uint8_t> & want, const std::vector<uint8_t> & got, const char * what, int il,
                    int row, int slot, int proj, uint64_t file_off) {
        ++verify_checked;
        if (want.size() == got.size() && memcmp(want.data(), got.data(), want.size()) == 0) {
            return true;
        }
        size_t first = want.size(), n_diff = 0;
        for (size_t i = 0; i < std::min(want.size(), got.size()); ++i) {
            if (want[i] != got[i]) {
                first = std::min(first, i);
                ++n_diff;
            }
        }
        if (verify_bad++ < 64) {
            fprintf(stderr, "deepseek41_tiered: VERIFY %s mismatch: layer %d row %d slot %d proj %d (file offset %llu): "
                            "%zu of %zu bytes differ, first at %zu\n",
                    what, il, row, slot, proj, (unsigned long long) file_off, n_diff, want.size(), first);
        }
        return false;
    }

    // device bytes of cache/overflow slot `slot` vs a buffered file read of global row `row` of layer ly
    void verify_slot(const layer & ly, int row, int slot, bool ovf, const char * what) {
        const int j = row - ly.lo;
        if (j < 0 || j >= ly.n_tail) {
            if (verify_bad++ < 64) {
                fprintf(stderr, "deepseek41_tiered: VERIFY %s: layer %d row %d is outside the span [%d, %d)\n", what, ly.il,
                        row, ly.lo, ly.lo + ly.n_tail);
            }
            return;
        }
        const source & sr = ly.srcs[ly.src_of[j]];
        const uint64_t jl = (uint64_t) (j - sr.lo);
        std::vector<uint8_t> want, got;
        for (int p = 0; p < N_PROJ; ++p) {
            want.resize(ly.part[p]);
            got.resize(ly.part[p]);
            const uint64_t at = sr.off[p] + jl * ly.part[p];
            files_buf[sr.file[p]].pread_full(want.data(), ly.part[p], at);
            ggml_backend_tensor_get(ovf ? ly.ovf[p] : ly.cache[p], got.data(), (size_t) slot * ly.part[p], ly.part[p]);
            verify_cmp(want, got, what, ly.il, row, slot, p, at);
        }
    }

    // once, before the first forward (the resident tensors are loaded by then)
    void verify_resident_once() {
        if (verify <= 0 || rchecks_done) {
            return;
        }
        rchecks_done = true;
        const long bad0 = verify_bad, n0 = verify_checked;
        std::vector<uint8_t> want, got;
        for (const auto & rc : rchecks) {
            const int js[3] = {0, rc.n / 2, rc.n - 1};
            for (int s = 0; s < 3; ++s) {
                const int j = js[s];
                if (s > 0 && j == js[s - 1]) {
                    continue;
                }
                for (int p = 0; p < N_PROJ; ++p) {
                    if (rc.t[p] == nullptr || rc.t[p]->buffer == nullptr) {
                        continue;
                    }
                    want.resize(rc.part[p]);
                    got.resize(rc.part[p]);
                    const uint64_t at = rc.off[p] + (uint64_t) j * rc.part[p];
                    files_buf[rc.file[p]].pread_full(want.data(), rc.part[p], at);
                    ggml_backend_tensor_get(rc.t[p], got.data(), (size_t) j * rc.part[p], rc.part[p]);
                    char what[64];
                    snprintf(what, sizeof(what), "resident pool %d", rc.q);
                    verify_cmp(want, got, what, rc.il, j, j, p, at);
                }
            }
        }
        fprintf(stderr, "deepseek41_tiered: VERIFY resident pools vs file: %ld checks, %ld mismatches\n",
                verify_checked - n0, verify_bad - bad0);
    }

    // ------------------------------------------------------------------ LLAMA_TIERED_DUMP (debug, default off)
    // Record: "TDR1", int32 forward, layer, pool (-1: layer level), dtype (0 f32, 1 i32), int64 ne[4], int32 name length,
    // name bytes, then the elements (4 bytes each, ne0 fastest). Read by tools/tiered_dump_diff.py.
    FILE * dump_f = nullptr;
    int dump_n = 0, dump_fwd = 0;
    int dump_lo = 0, dump_hi = 3;      // LLAMA_TIERED_DUMP_LAYERS "a-b" (inclusive)
    int dump_max_tokens = 16;          // LLAMA_TIERED_DUMP_MAX_TOKENS: larger ubatches (e.g. the reserve graph) mark nothing
    bool dump_est_printed = false;

    uint32_t keep_mask = 0;            // LLAMA_TIERED_KEEP: bits of dump_kind() to mark as outputs, without a dump file

    bool dump_layer(int il, int64_t n_tokens) const {
        return (dump_f || keep_mask) && il >= dump_lo && il <= dump_hi && n_tokens <= dump_max_tokens;
    }

    static int dump_kind(const char * name) {
        static const char * kinds[] = {"ffn_in", "topk", "weights", "maps", "pool_ids", "pool_down", "pool_weighted", "pool_sum", "moe_out"};
        for (int i = 0; i < (int) (sizeof(kinds) / sizeof(kinds[0])); ++i) {
            if (strcmp(name, kinds[i]) == 0) {
                return i;
            }
        }
        return -1;
    }

    // index of this forward if it is dumped, else -1
    int dump_take() {
        return dump_f && dump_fwd < dump_n ? dump_fwd++ : -1;
    }

    void dump_raw(int fwd, int il, int pool, int dtype, const int64_t ne[4], const std::string & name, const void * data, size_t n_bytes) {
        const int32_t h[4] = {fwd, il, pool, dtype};
        const int32_t nl = (int32_t) name.size();
        fwrite("TDR1", 1, 4, dump_f);
        fwrite(h, sizeof(h), 1, dump_f);
        fwrite(ne, sizeof(int64_t), 4, dump_f);
        fwrite(&nl, sizeof(nl), 1, dump_f);
        fwrite(name.data(), 1, name.size(), dump_f);
        fwrite(data, 1, n_bytes, dump_f);
    }

    // reads a F32 or I32 tensor back row by row (views with contiguous rows are fine)
    void dump_tensor(int fwd, int il, int pool, const std::string & name, const ggml_tensor * t) {
        if (t->buffer == nullptr || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) || t->nb[0] != 4) {
            fprintf(stderr, "deepseek41_tiered: dump skips %s (layer %d pool %d)\n", name.c_str(), il, pool);
            return;
        }
        std::vector<uint8_t> buf((size_t) ggml_nelements(t) * 4);
        const size_t row = (size_t) t->ne[0] * 4;
        size_t o = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                    ggml_backend_tensor_get(t, buf.data() + o, i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], row);
                    o += row;
                }
            }
        }
        dump_raw(fwd, il, pool, t->type == GGML_TYPE_F32 ? 0 : 1, t->ne, name, buf.data(), buf.size());
    }

    // ------------------------------------------------------------------ LLAMA_TIERED_MISS=fetch
    // Custom op (CPU backend, between a tiered layer's top-k and its experts). src[0] = I32 top-k ids of the ubatch
    // (contiguous), dst = F32 [1, n_expert, 4]: plane 0 cache slot, 1 in-cache 0/1, 2 overflow slot, 3 in-overflow 0/1.
    // The scheduler copied src[0] off the GPU after synchronising it, so no kernel is reading the caches; the uploads
    // are synchronous and the next GPU split is queued after this returns.
    static void fetch_op(ggml_tensor * dst, int ith, int nth, void * ud) {
        (void) nth;
        if (ith != 0) {
            return;
        }
        layer & ly = *(layer *) ud;
        const ggml_tensor * req = dst->src[0];
        GGML_ASSERT(req->type == GGML_TYPE_I32 && ggml_is_contiguous(req) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
        ly.rt->fetch_sync(ly, (const int32_t *) req->data, (int) ggml_nelements(req), (float *) dst->data);
    }

    void fetch_sync(layer & ly, const int32_t * req, int n, float * maps) {
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<deepseek41_tiered_lru::fetch> to_cache;
        std::vector<int> to_ovf;
        ly.lru.fetch_plan(req, n, to_cache, to_ovf);
        if ((int) to_ovf.size() > n_ovf) {
            fprintf(stderr, "deepseek41_tiered: layer %d needs %zu overflow slots, have %d (lower n_ubatch or raise "
                            "LLAMA_TIERED_OVERFLOW)\n", ly.il, to_ovf.size(), n_ovf);
            abort();
        }
        std::vector<std::shared_ptr<job>> jobs;
        jobs.reserve(to_cache.size() + to_ovf.size());
        {
            std::lock_guard<std::mutex> g(mu);
            for (const auto & f : to_cache) {
                auto jb = std::make_shared<job>();
                jb->li = ly.li; jb->row = f.row; jb->slot = f.slot;
                jobs.push_back(jb);
                queue.push_back(jb);
            }
            for (size_t i = 0; i < to_ovf.size(); ++i) {
                auto jb = std::make_shared<job>();
                jb->li = ly.li; jb->row = to_ovf[i]; jb->slot = (int) i; jb->ovf = true;
                jobs.push_back(jb);
                queue.push_back(jb);
            }
        }
        if (!jobs.empty()) {
            cv.notify_all();
        }
        // land in issue order (the bounded ring cannot deadlock, as in commit)
        for (auto & jb : jobs) {
            {
                std::unique_lock<std::mutex> lk(mu);
                dcv.wait(lk, [&] { return jb->done; });
            }
            if (!jb->err.empty()) {
                fprintf(stderr, "deepseek41_tiered: %s\n", jb->err.c_str());
                abort();
            }
            upload(ly, jb->slot, jb->buf, jb->ovf);
            if (verify > 0) {
                verify_slot(ly, jb->row, jb->slot, jb->ovf, jb->ovf ? "overflow" : "fetch");
            }
            {
                std::lock_guard<std::mutex> g(mu);
                ring_free.push_back(jb->buf);
                jb->buf = nullptr;
            }
            cv.notify_all();
        }
        float * m_slot = maps;
        float * m_in   = maps + n_expert;
        float * o_slot = maps + 2 * n_expert;
        float * o_in   = maps + 3 * n_expert;
        for (int e = 0; e < n_expert; ++e) {
            const int s = e >= ly.lo ? ly.lru.slot_of(e) : -1;
            m_slot[e] = s < 0 ? 0.0f : (float) s;
            m_in[e]   = s < 0 ? 0.0f : 1.0f;
            o_slot[e] = 0.0f;
            o_in[e]   = 0.0f;
        }
        for (size_t i = 0; i < to_ovf.size(); ++i) {
            o_slot[to_ovf[i]] = (float) i;
            o_in[to_ovf[i]]   = 1.0f;
        }
        if (verify >= 2) {
            // every requested row present exactly once, with the right bytes; no two rows on one slot
            std::vector<int> owner(ly.k, -1);
            for (int e = ly.lo; e < ly.lo + ly.n_tail; ++e) {
                const int s = ly.lru.slot_of(e);
                if (s < 0) {
                    continue;
                }
                if (s >= ly.k || owner[s] >= 0) {
                    if (verify_bad++ < 64) {
                        fprintf(stderr, "deepseek41_tiered: VERIFY layer %d: row %d has slot %d (k %d, owner %d)\n", ly.il,
                                e, s, ly.k, s < ly.k ? owner[s] : -2);
                    }
                    continue;
                }
                owner[s] = e;
            }
            std::vector<uint8_t> seen(n_expert, 0);
            for (int i = 0; i < n; ++i) {
                const int e = req[i];
                if (e < ly.lo || e >= ly.lo + ly.n_tail || seen[e]) {
                    continue;
                }
                seen[e] = 1;
                if (m_in[e] != 0.0f) {
                    verify_slot(ly, e, (int) m_slot[e], false, "request");
                } else if (o_in[e] != 0.0f) {
                    verify_slot(ly, e, (int) o_slot[e], true, "request(overflow)");
                } else if (verify_bad++ < 64) {
                    fprintf(stderr, "deepseek41_tiered: VERIFY layer %d: requested row %d is in neither cache\n", ly.il, e);
                }
            }
        }
        fetched_sync += (long) jobs.size();
        ovf_fetched  += (long) to_ovf.size();
        if (!jobs.empty()) {
            fwd_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }

    // fetch mode, after a compute: close the forward's wait accounting
    void end_forward_fetch(int n_tokens) {
        fwd_wait.push_back(fwd_wait_ms);
        fwd_wait_tok.push_back(n_tokens > 0 ? fwd_wait_ms / n_tokens : 0.0);
        fwd_wait_ms = 0;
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
        long total = 0;
        try {
            for (auto & ly : layers) {
                for (int j = 0; j < ly.n_tail; ++j) {
                    read_expert(ly, j, buf);
                    upload(ly, j, buf);
                    if (verify > 0) {
                        verify_slot(ly, ly.lo + j, j, false, "fill");
                    }
                }
                total += (long) (rec_bytes(ly) * (size_t) ly.n_tail);
            }
        } catch (...) {
            deepseek41_aligned_free(buf);
            throw;
        }
        deepseek41_aligned_free(buf);
        bytes_read += total;
    }

    // load-time warm start of layer li (after start()): put rows into free slots, read through the fetch threads;
    // the caller lands them with commit(false)
    void preload(int li, const std::vector<int> & rows) {
        layer & ly = layers[li];
        fetch_tmp.clear();
        ly.lru.preload(rows, fetch_tmp);
        enqueue(li, ly);
    }

    // ------------------------------------------------------------------ per forward
    // after a compute: req = [R, topk] unmasked ids of layer li
    void plan(int li, const int32_t * req, int R, int topk) {
        layer & ly = layers[li];
        fetch_tmp.clear();
        evict_tmp.clear();
        ly.lru.on_forward(req, R, topk, fetch_tmp, evict_tmp);
        enqueue(li, ly);
    }

    void enqueue(int li, layer & ly) {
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

    // before a compute: land every pending fetch, in plan order (count = false: load-time preload, not a forward)
    void commit(bool count = true) {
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
                if (verify > 0) {
                    verify_slot(ly, jb->row, jb->slot, false, count ? "commit" : "warm");
                }
                {
                    std::lock_guard<std::mutex> g(mu);
                    ring_free.push_back(jb->buf);
                    jb->buf = nullptr;
                }
                cv.notify_all();
            }
            ly.pending.clear();
        }
        if (!count) {
            return;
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
    // fetch mode
    long fetched_sync = 0, ovf_fetched = 0;
    double fwd_wait_ms = 0;
    std::vector<double> fwd_wait, fwd_wait_tok;   // per forward: fetch wait ms, and that / n_tokens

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
        int n = snprintf(b, sizeof(b),
                 "{\"k\": %d, \"fixed\": %s, \"layers\": %zu, \"forwards\": %ld, \"rows_layer_sum\": %ld, \"req_tail\": %ld, "
                 "\"hits\": %ld, \"fetches\": %ld, \"evictions\": %ld, \"trimmed\": %ld, \"bytes_read\": %ld, \"read_ms\": %.1f, "
                 "\"commit_ms_sum\": %.1f, \"commit_ms_p50\": %.3f, \"commit_ms_p99\": %.3f, \"commits_with_io\": %zu}",
                 k, fixed ? "true" : "false", layers.size(), forwards, rows, req, hits, fetches, ev, tr, bytes_read.load(),
                 read_us.load() / 1e3, sum, pct(0.5), pct(0.99), c.size());
        std::string out(b, (size_t) std::max(0, std::min(n, (int) sizeof(b) - 1)));
        bool any_merged = false;
        for (const auto & ly : layers) {
            any_merged = any_merged || ly.merged;
        }
        if (miss_fetch) {
            auto pcts = [](std::vector<double> v, double & s, double & p50, double & p99) {
                std::sort(v.begin(), v.end());
                s = 0;
                for (double x : v) {
                    s += x;
                }
                p50 = v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t) (0.5  * (double) v.size()))];
                p99 = v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t) (0.99 * (double) v.size()))];
            };
            double ws, w50, w99, ts, t50, t99;
            pcts(fwd_wait, ws, w50, w99);
            pcts(fwd_wait_tok, ts, t50, t99);
            out.pop_back();
            snprintf(b, sizeof(b),
                     ", \"miss\": \"fetch\", \"n_ovf\": %d, \"misses_fetched\": %ld, \"overflow_fetched\": %ld, "
                     "\"fetch_wait_ms_sum\": %.1f, \"fetch_wait_ms_fwd_p50\": %.3f, \"fetch_wait_ms_fwd_p99\": %.3f, "
                     "\"fetch_wait_ms_tok_p50\": %.3f, \"fetch_wait_ms_tok_p99\": %.3f}",
                     n_ovf, fetched_sync, ovf_fetched, ws, w50, w99, t50, t99);
            out += b;
        }
        if (!any_merged) {
            return out;   // no merged span: the line is unchanged
        }
        // per layer group: plain tail layers and merged-span layers
        out.pop_back();   // the closing brace
        out += ", \"groups\": {";
        for (int g = 0; g < 2; ++g) {
            long gl = 0, grows = 0, greq = 0, ghits = 0, gfetch = 0, gev = 0, gtr = 0, gpre = 0, govf = 0, gbytes = 0;
            int kmin = 0, kmax = 0, nmin = 0, nmax = 0;
            for (const auto & ly : layers) {
                if (ly.merged != (g == 1)) {
                    continue;
                }
                kmin = gl ? std::min(kmin, ly.k) : ly.k;
                kmax = gl ? std::max(kmax, ly.k) : ly.k;
                nmin = gl ? std::min(nmin, ly.n_tail) : ly.n_tail;
                nmax = gl ? std::max(nmax, ly.n_tail) : ly.n_tail;
                ++gl;
                grows += ly.lru.rows; greq += ly.lru.req_tail; ghits += ly.lru.hits; gfetch += ly.lru.fetches;
                gev += ly.lru.evictions; gtr += ly.lru.trimmed; gpre += ly.lru.preloaded; govf += ly.lru.overflowed;
                gbytes += (long) (rec_bytes(ly) * (size_t) ly.k);
            }
            snprintf(b, sizeof(b),
                     "%s\"%s\": {\"layers\": %ld, \"k_min\": %d, \"k_max\": %d, \"span_min\": %d, \"span_max\": %d, "
                     "\"cache_bytes\": %ld, \"rows_layer_sum\": %ld, \"req_tail\": %ld, \"hits\": %ld, \"fetches\": %ld, "
                     "\"evictions\": %ld, \"trimmed\": %ld, \"preloaded\": %ld, \"overflowed\": %ld, \"hit_rate\": %.4f}",
                     g ? ", " : "", g ? "merged" : "tail", gl, kmin, kmax, nmin, nmax, gbytes, grows, greq, ghits, gfetch,
                     gev, gtr, gpre, govf, greq ? (double) ghits / (double) greq : 0.0);
            out += b;
        }
        out += "}}";
        return out;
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
                read_expert(layers[jb->li], jb->row - layers[jb->li].lo, jb->buf);   // cache or overflow job alike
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
