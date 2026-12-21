#pragma once

// LRU residency policy of the tiered tail experts (DeepSeek-V4.1 384 GGUF). Port of the CUDA engine's lf::LruPolicy
// (deepseek-v4.1-flash-reap-thor, cuda/include/lf_policy.h, the C2a U312L policy, d = 1):
//   - a requested tail row in the cache is a hit (moved to MRU);
//   - a miss is fetched once per forward (dedupe in request order), inserted MRU in request order, evicting from the
//     LRU end above k; when one forward misses more than k rows, only the last k are kept (the rest would be evicted
//     by their own insertion).
// Pure C++, no ggml: tests/test-deepseek41-tiered.cpp checks it against the engine header when that is present.

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <list>
#include <vector>

struct deepseek41_tiered_lru {
    struct fetch {
        int row;
        int slot;
    };

    std::vector<uint8_t> tail;   // [n_expert] 1 = tail row (may be cached), 0 = resident row
    int k = 0;

    // telemetry, summed over forwards
    long rows = 0, req_tail = 0, hits = 0, fetches = 0, evictions = 0, trimmed = 0, preloaded = 0;

    deepseek41_tiered_lru() = default;
    deepseek41_tiered_lru(std::vector<uint8_t> is_tail, int k_) : tail(std::move(is_tail)), k(k_) { reset(); }

    void reset() {
        lru.clear();
        pos.assign(tail.size(), std::list<int>::iterator());   // value-initialised: never a dangling end()
        slot.assign(tail.size(), -1);
        pend_mark.assign(tail.size(), 0);
        pend_epoch = 0;
        free_slots.clear();
        for (int s = k - 1; s >= 0; --s) {
            free_slots.push_back(s);   // pop_back hands out slot 0 first
        }
    }

    // Load-time warm start: insert rows (tail rows not yet cached) in the given order, the first one at the LRU end,
    // into free slots only (never evicts; stops when the cache is full). Appends one fetch per inserted row. Not counted
    // as requests or fetches.
    void preload(const std::vector<int> & rows_in, std::vector<fetch> & out_fetch) {
        for (int e : rows_in) {
            if ((int) lru.size() >= k || free_slots.empty()) {
                break;
            }
            if (e < 0 || e >= (int) tail.size() || !tail[e] || slot[e] >= 0) {
                continue;
            }
            lru.push_back(e);
            pos[e] = std::prev(lru.end());
            const int s = free_slots.back();
            free_slots.pop_back();
            slot[e] = s;
            out_fetch.push_back({e, s});
            ++preloaded;
        }
    }

    int slot_of(int row) const { return slot[row]; }
    int size() const { return (int) lru.size(); }
    std::vector<int> order() const { return std::vector<int>(lru.begin(), lru.end()); }   // LRU first

    // req: R rows x topk expert ids (unmasked top-k, rank order). Appends to out_fetch / out_evict.
    void on_forward(const int32_t * req, int R, int topk, std::vector<fetch> & out_fetch, std::vector<int> & out_evict) {
        rows += R;
        pend.clear();
        // per-forward dedupe stamp (O(1) per request; the cache may hold hundreds of rows with a merged span)
        if (++pend_epoch == 0) {
            std::fill(pend_mark.begin(), pend_mark.end(), 0);
            pend_epoch = 1;
        }
        long f = 0, tr = 0;
        for (int i = 0; i < R; ++i) {
            for (int j = 0; j < topk; ++j) {
                const int e = req[i*topk + j];
                if (e < 0 || e >= (int) tail.size() || !tail[e]) {
                    continue;
                }
                ++req_tail;
                if (slot[e] >= 0) {   // cached <=> in the LRU list
                    ++hits;
                    lru.splice(lru.end(), lru, pos[e]);
                    continue;
                }
                if (k == 0) {
                    continue;
                }
                if (pend_mark[e] == pend_epoch) {
                    continue;
                }
                pend_mark[e] = pend_epoch;
                pend.push_back(e);
            }
        }
        f = (long) pend.size();
        if ((int) pend.size() > k) {
            tr = (long) pend.size() - k;
            pend.erase(pend.begin(), pend.end() - k);
        }
        fetches += f - tr;
        trimmed += tr;
        for (int e : pend) {
            lru.push_back(e);
            pos[e] = std::prev(lru.end());
            int s;
            if ((int) lru.size() > k) {
                const int v = lru.front();
                lru.pop_front();
                pos[v] = std::list<int>::iterator();
                s = slot[v];
                slot[v] = -1;
                out_evict.push_back(v);
                ++evictions;
            } else {
                s = free_slots.back();
                free_slots.pop_back();
            }
            slot[e] = s;
            out_fetch.push_back({e, s});
        }
    }

private:
    std::list<int> lru;
    std::vector<std::list<int>::iterator> pos;   // [n_expert] valid iff slot[row] >= 0
    std::vector<int> slot, free_slots, pend;
    std::vector<uint32_t> pend_mark;             // [n_expert] == pend_epoch: already pending this forward
    uint32_t pend_epoch = 0;
};
