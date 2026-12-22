#include "llama-hparams.h"
#include "models.h"

#include "llama-kv-cache-dsv4.h"
#include "deepseek41-engram-revcheck.h"
#include "deepseek41-engram-rowstore.h"
#include "deepseek41-candidates.h"
#include "deepseek41-tiered.h"
#include "llama-model-loader.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>
#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// DeepSeek-V4.1.
//
// Shares almost everything with DeepSeek-V4: the hyper-connection stream, the MoE, the latent
// attention and the compressed KV cache. Three things differ.
//
// 1. The hyper-connection coefficients lag by one sublayer. A sublayer computes the mix that the
//    NEXT one consumes, so attention uses what the previous layer's FFN produced. V4 computes and
//    consumes in the same sublayer.
// 2. There is no learned hyper-connection head. Nothing is left to collapse the copies with in V4,
//    which is why it needs one; here the last layer's FFN mix is still unused and does the job.
//    These two facts explain each other, and the file ships no output_hc_* tensors.
// 3. The engram tables: n-gram keyed lookups added into the stream at a few layers.
//
// The sparse attention also differs. V4 compresses KV on every layer at one of two fixed ratios;
// V4.1 compresses on a few source layers and the layers after each source read the same rows, and
// it derives index keys from that shared latent rather than from a second compressor. See
// build_attention_v41().
//
// The two-level candidate mask (deepseek41-candidates.h) is built when the file carries the
// %s.candidate.* keys. It keeps every block until the compressed length passes
// candidate_topk_blocks * candidate_block_size, so below that the graph is the one without it.
// Without the keys llama_context caps the context there instead.

// ggml_cont(ggml_permute(t, 2, 1, 0, 3)) for a contiguous [a, b, c, 1], as two dim-0/1 transposes.
// The CUDA copy only tiles a 0<->1 swap; the direct 0<->2 permute of the indexer score fell to the
// scalar copy at ~128 MB/s (seconds per layer at 32K rows, 79% of GPU time in the m7 profile).
// Pure copies, so the result is bit-identical.
static ggml_tensor * dsv41_swap02(ggml_context * ctx, ggml_tensor * t) {
    if (t->ne[3] != 1 || !ggml_is_contiguous(t)) {
        return ggml_cont(ctx, ggml_permute(ctx, t, 2, 1, 0, 3));
    }
    const int64_t a = t->ne[0], b = t->ne[1], c = t->ne[2];
    ggml_tensor * x = ggml_cont(ctx, ggml_transpose(ctx, ggml_reshape_2d(ctx, t, a, b*c)));   // [b, c, a]
    x = ggml_reshape_3d(ctx, x, b, c, a);
    return ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));                                // [c, b, a]
}

// mean over the hyper-connection copies; deepseek4.cpp keeps its own copy of this
static ggml_tensor * dsv41_hc_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t hc = x->ne[1];

    ggml_tensor * acc = ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, x->ne[0], x->ne[2], x->nb[2], s*x->nb[1]));
    }
    return ggml_scale(ctx, acc, 1.0f/hc);
}

int llama_model_deepseek41::engram_index(int il) const {
    for (uint32_t e = 0; e < engram_n_layer; ++e) {
        if (hparams.engram_layer_ids[e] == (uint32_t) il) {
            return (int) e;
        }
    }
    return -1;
}

void llama_model_deepseek41::load_arch_hparams(llama_model_loader & ml) {
    llama_model_deepseek4::load_arch_hparams(ml);

    ml.get_arr_n(LLM_KV_ENGRAM_LAYER_IDS, engram_n_layer);
    if (engram_n_layer == 0 || engram_n_layer > LLAMA_MAX_LAYERS) {
        throw std::runtime_error(format("DeepSeek-V4.1 engram layer count %u is out of range", engram_n_layer));
    }
    ml.get_arr(LLM_KV_ENGRAM_LAYER_IDS, hparams.engram_layer_ids);

    ml.get_key(LLM_KV_ENGRAM_HEAD_COUNT,     hparams.engram_n_head);
    ml.get_key(LLM_KV_ENGRAM_KEY_LENGTH,     hparams.engram_key_length);
    ml.get_key(LLM_KV_ENGRAM_MAX_NGRAM_SIZE, hparams.engram_max_ngram_size);
    ml.get_key(LLM_KV_ENGRAM_PAD_ID,         engram_pad_id);

    ml.get_key(LLM_KV_REAP_SOURCE_REVISION, engram_source_revision, false);
    if (ml.get_arr(LLM_KV_ENGRAM_SOURCE_SHA256, engram_source_sha256, false) && engram_source_sha256.size() != engram_n_layer) {
        throw std::runtime_error(format("engram.source_sha256 has %zu entries, expected %u", engram_source_sha256.size(), engram_n_layer));
    }

    if (hparams.engram_n_head == 0 || hparams.engram_max_ngram_size < 2) {
        throw std::runtime_error("DeepSeek-V4.1 engram needs at least one head and a 2-gram");
    }

    for (uint32_t e = 0; e < engram_n_layer; ++e) {
        if (hparams.engram_layer_ids[e] >= hparams.n_layer()) {
            throw std::runtime_error(format("engram layer %u is out of range", hparams.engram_layer_ids[e]));
        }
    }

    // optional REAP heal gain on the routed-expert sum, one f32 per decoder layer
    hparams.reap_routed_gain.fill(1.0f);
    hparams.reap_has_routed_gain = false;
    {
        std::vector<float> gain;
        if (ml.get_arr(LLM_KV_REAP_ROUTED_GAIN, gain, false)) {
            if (gain.size() != hparams.n_layer()) {
                throw std::runtime_error(format("reap.routed_gain has %zu entries, expected one per layer (%u)",
                                                gain.size(), hparams.n_layer()));
            }
            for (size_t il = 0; il < gain.size(); ++il) {
                if (!std::isfinite(gain[il]) || gain[il] <= 0.0f) {
                    throw std::runtime_error(format("reap.routed_gain[%zu] = %f is not a positive finite gain", il, gain[il]));
                }
                hparams.reap_routed_gain[il] = gain[il];
                hparams.reap_has_routed_gain |= gain[il] != 1.0f;
            }
            LLAMA_LOG_INFO("%s: REAP routed-expert heal gain present (layer 0: %.6f, layer %zu: %.6f)\n", __func__,
                           gain.front(), gain.size() - 1, gain.back());
        }
    }

    // optional two-level candidate mask; checked against the layer roles in load_arch_tensors
    {
        uint32_t src = 0;
        hparams.dsv41_candidate_source      = -1;
        hparams.dsv41_candidate_topk_blocks = 0;
        hparams.dsv41_candidate_block_size  = 0;
        if (ml.get_key(LLM_KV_CANDIDATE_SOURCE_LAYER, src, false)) {
            ml.get_key(LLM_KV_CANDIDATE_TOPK_BLOCKS, hparams.dsv41_candidate_topk_blocks);
            ml.get_key(LLM_KV_CANDIDATE_BLOCK_SIZE,  hparams.dsv41_candidate_block_size);
            if (src >= hparams.n_layer()) {
                throw std::runtime_error(format("candidate source layer %u is out of range", src));
            }
            // the compressed plans and caches are padded to multiples of 256 rows, and a block
            // must not straddle that end
            const uint32_t bs = hparams.dsv41_candidate_block_size;
            if (hparams.dsv41_candidate_topk_blocks == 0 || bs == 0 || 256 % bs != 0) {
                throw std::runtime_error(format("candidate mask: %u blocks of %u rows is not supported "
                                                "(need at least one block, and a block size dividing 256)",
                                                hparams.dsv41_candidate_topk_blocks, bs));
            }
            hparams.dsv41_candidate_source = (int32_t) src;
        }
    }

    // optional per-pool routed experts; absent KV => single ffn_*_exps tensors per layer
    {
        std::vector<uint32_t> pool_count;
        const std::string arch_name = ml.get_arch_name();
        if (ml.get_arr(arch_name + ".expert_pool_count", pool_count, false)) {
            const uint32_t n_main = hparams.n_layer();
            if (pool_count.size() < n_main) {
                throw std::runtime_error(format("expert_pool_count has %zu entries, need %u", pool_count.size(), n_main));
            }
            expert_pool_bounds.assign(n_main, {});
            for (uint32_t il = 0; il < n_main; ++il) {
                if (pool_count[il] == 0) {
                    continue;   // this layer uses the plain ffn_*_exps tensors
                }
                auto & b = expert_pool_bounds[il];
                ml.get_arr(arch_name + ".expert_pool_bounds." + std::to_string(il), b, true);
                bool ok = b.size() == (size_t) pool_count[il] + 1 && b.front() == 0 && b.back() == hparams.n_expert;
                for (size_t k = 1; ok && k < b.size(); ++k) {
                    ok = b[k] > b[k - 1];
                }
                if (!ok) {
                    throw std::runtime_error(format("layer %u: expert_pool_bounds must be 0 < ... < n_expert (%u) with %u pools",
                                                    il, hparams.n_expert, pool_count[il]));
                }
            }
        }
    }

    // optional tiered tail pool per layer (384 GGUF); 0xFFFFFFFF = none
    {
        const std::string key = ml.get_arch_name() + ".expert_tiered_pool";
        if (ml.get_arr(key, expert_tiered_pool, false)) {
            if (expert_tiered_pool.size() < hparams.n_layer() || expert_pool_bounds.size() < hparams.n_layer()) {
                throw std::runtime_error(format("%s has %zu entries, need %u (and expert_pool_bounds)", key.c_str(),
                                                expert_tiered_pool.size(), hparams.n_layer()));
            }
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                const uint32_t p = expert_tiered_pool[il];
                if (p == 0xFFFFFFFFu) {
                    continue;
                }
                const auto & b = expert_pool_bounds[il];
                // the tail pool is the last pool, after at least one resident pool
                if (b.size() < 3 || p + 2 != b.size()) {
                    throw std::runtime_error(format("layer %u: tiered pool %u must be the last of %zu pools", il, p,
                                                    b.size() ? b.size() - 1 : 0));
                }
            }
        }
    }

    ml.get_arr(LLM_KV_ENGRAM_MULTIPLIERS, engram_multipliers);
    ml.get_arr(LLM_KV_ENGRAM_PRIMES,      engram_primes);
    ml.get_arr(LLM_KV_ENGRAM_OFFSETS,     engram_offsets);
    ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,   engram_token_map);

    // the hash indexes straight into these, so a short array would read past the end
    const size_t n_bucket = (size_t) (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;

    if (engram_multipliers.size() != (size_t) engram_n_layer * hparams.engram_max_ngram_size) {
        throw std::runtime_error("engram multiplier count does not match layers * ngram size");
    }
    if (engram_primes.size() != (size_t) engram_n_layer * n_bucket ||
        engram_offsets.size() != engram_primes.size()) {
        throw std::runtime_error("engram prime or offset count does not match layers * buckets");
    }
    for (uint64_t p : engram_primes) {
        if (p == 0) {
            throw std::runtime_error("engram prime of zero would divide by zero in the hash");
        }
    }
}

void llama_model_deepseek41::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;

    const int64_t n_embd_head   = hparams.n_embd_head_k();
    const int64_t o_groups      = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank   = hparams.dsv4_o_lora_rank;
    const int64_t hc_mult       = hparams.dsv4_hc_mult;
    const int64_t hc_dim        = hc_mult * n_embd;
    const int64_t hc_mix_dim    = (2 + hc_mult) * hc_mult;
    const int64_t n_embd_indexer = hparams.indexer_head_size;

    if (!expert_tiered_pool.empty()) {
        setup_tiered(ml);
    }

    if ((size_t) n_vocab > engram_token_map.size()) {
        throw std::runtime_error(format("engram token map has %zu entries, too few for %" PRId64 " tokens",
                                        engram_token_map.size(), n_vocab));
    }

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        layer.attn_sinks    = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,    "weight", i), {n_head}, 0);
        layer.wq_a          = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,      "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM, "weight", i), {q_lora_rank}, 0);
        layer.wq_b          = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,      "weight", i), {q_lora_rank, n_head * n_embd_head}, 0);
        layer.wkv           = create_tensor(tn(LLM_TENSOR_ATTN_KV,       "weight", i), {n_embd, n_embd_head}, 0);
        layer.attn_kv_norm  = create_tensor(tn(LLM_TENSOR_ATTN_KV_NORM,  "weight", i), {n_embd_head}, 0);
        // the file lays wo_a out as (n_head * n_embd_head / o_groups, o_lora_rank * o_groups),
        // so reshape at load and keep the graph free of it
        layer.wo_a          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A,    "weight", i), {n_head * n_embd_head / o_groups, o_lora_rank, o_groups}, TENSOR_ALLOW_RESHAPE);
        layer.wo_b          = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B,    "weight", i), {o_groups * o_lora_rank, n_embd}, 0);

        layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {hc_mix_dim}, 0);
        layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {3}, 0);
        layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc_dim, hc_mix_dim}, 0);
        layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {hc_mix_dim}, 0);
        layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {3}, 0);

        // Only the KV source layers carry a compressor, and only those with a ratio above 1 pool
        // with a gate, so both are optional rather than keyed off the ratio the way V4 does it.
        layer.attn_comp_wkv   = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WKV,   "weight", i), {n_embd, n_embd_head}, TENSOR_NOT_REQUIRED);
        layer.attn_comp_wgate = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_WGATE, "weight", i), {n_embd, n_embd_head}, TENSOR_NOT_REQUIRED);
        layer.attn_comp_norm  = create_tensor(tn(LLM_TENSOR_ATTN_COMPRESSOR_NORM,  "weight", i), {n_embd_head}, TENSOR_NOT_REQUIRED);

        // An index source scores queries against shared index keys. Only a layer that also
        // compresses its own KV builds those keys; the rest read what an earlier layer published.
        layer.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {q_lora_rank, hparams.indexer_n_head * n_embd_indexer}, TENSOR_NOT_REQUIRED);
        layer.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, hparams.indexer_n_head}, TENSOR_NOT_REQUIRED);
        layer.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd_head, n_embd_indexer}, TENSOR_NOT_REQUIRED);
        layer.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {n_embd_indexer}, TENSOR_NOT_REQUIRED);

        // Optional NVFP4 per-tensor global scales (ModelOpt weight_scale_2), written by the converter
        // as "<name>.scale" F32 [1]. GGML_TYPE_NVFP4 blocks carry only the E4M3 sub-block scales, so
        // the graph multiplies the matmul result by this scalar. Absent tensors leave the pointers
        // null and every site below degrades to a plain matmul. The shared-expert scales are picked up
        // by the generic ".scale" pass in llama_model::load_tensors (ffn_*_shexp_s).
        layer.wq_a_s = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
        layer.wq_b_s = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,   "scale", i), {1}, TENSOR_NOT_REQUIRED);
        layer.wkv_s  = create_tensor(tn(LLM_TENSOR_ATTN_KV,    "scale", i), {1}, TENSOR_NOT_REQUIRED);
        layer.wo_a_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT_A, "scale", i), {1}, TENSOR_NOT_REQUIRED);
        layer.wo_b_s = create_tensor(tn(LLM_TENSOR_ATTN_OUT_B, "scale", i), {1}, TENSOR_NOT_REQUIRED);
        if (layer.indexer_attn_q_b) {
            layer.indexer_attn_q_b_s = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "scale", i), {1}, TENSOR_NOT_REQUIRED);
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);
        // vision variant only: routing bias for image tokens
        layer.ffn_exp_probs_b_vl = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B_VL, "bias", i), {n_expert}, TENSOR_NOT_REQUIRED);
        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);

        const std::vector<uint32_t> * pb =
            (size_t) i < expert_pool_bounds.size() && !expert_pool_bounds[i].empty() ? &expert_pool_bounds[i] : nullptr;
        if (pb == nullptr) {
            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp, n_embd,   n_expert}, 0);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd,   n_ff_exp, n_expert}, 0);
        } else {
            // blk.i.ffn_*_exps.pool<p>.weight, expert j of pool p = global slot lo_p + j
            if (expert_pools.size() != (size_t) n_layer) {
                expert_pools.assign(n_layer, {});
            }
            const size_t n_pool = pb->size() - 1;
            std::vector<llm_moe_pool> pools(n_pool);
            for (size_t p = 0; p < n_pool; ++p) {
                const std::string suffix = "pool" + std::to_string(p) + ".weight";
                const int64_t n_e = (int64_t) (*pb)[p + 1] - (int64_t) (*pb)[p];
                pools[p].lo   = (int32_t) (*pb)[p];
                pools[p].hi   = (int32_t) (*pb)[p + 1];
                const bool tiered_p = tiered_mode && (size_t) i < expert_tiered_pool.size() &&
                    (expert_tiered_pool[i] == p ||
                     // merged span: the pool before the tail is served from the same cache
                     ((size_t) i < tiered_merged.size() && tiered_merged[i] && expert_tiered_pool[i] == p + 1));
                if (tiered_p) {
                    // tiered: never loaded; create_tiered_cache() reads the file offsets and puts a cache here
                    create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, suffix.c_str(), i), {n_embd,   n_ff_exp, n_e}, TENSOR_SKIP);
                    create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, suffix.c_str(), i), {n_ff_exp, n_embd,   n_e}, TENSOR_SKIP);
                    create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   suffix.c_str(), i), {n_embd,   n_ff_exp, n_e}, TENSOR_SKIP);
                    continue;
                }
                pools[p].gate = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, suffix.c_str(), i), {n_embd,   n_ff_exp, n_e}, 0);
                pools[p].down = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, suffix.c_str(), i), {n_ff_exp, n_embd,   n_e}, 0);
                pools[p].up   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   suffix.c_str(), i), {n_embd,   n_ff_exp, n_e}, 0);
            }
            if (n_pool == 1) {
                // one pool spans all slots: plain tensors, unchanged graph
                layer.ffn_gate_exps = pools[0].gate;
                layer.ffn_down_exps = pools[0].down;
                layer.ffn_up_exps   = pools[0].up;
            } else {
                expert_pools[i] = std::move(pools);
            }
        }

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd                    }, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd,                     n_ff_exp * n_expert_shared}, 0);

        const int eg = engram_index(i);
        if (eg >= 0) {
            const int64_t n_cols = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
            const int64_t key_len = hparams.engram_key_length;

            // The table has hundreds of millions of rows and is far too large to hold in memory,
            // but each token only touches n_cols of them, so read those rows on demand: from the
            // O_DIRECT row file when one is given, else lazily from the GGUF.
            const std::string embd_name = tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i).str();
            const auto * embd_w = ml.get_weight(embd_name.c_str());
            const char * row_dir = getenv("LLAMA_ENGRAM_ROWFILE_DIR");
            if (row_dir != nullptr && *row_dir) {
                if (engram_rowstore.empty()) {
                    engram_rowstore.resize(engram_n_layer);
                }
                const std::string path = format("%s/engram_L%d.v41rows", row_dir, i);
                engram_rowstore[eg] = std::make_shared<deepseek41_engram_rowstore>(path, (uint32_t) i);
                if (engram_rowstore[eg]->key_len != key_len) {
                    throw std::runtime_error(format("%s has rows of %u values, the model wants %" PRId64,
                                                    path.c_str(), engram_rowstore[eg]->key_len, key_len));
                }
                const auto rc = deepseek41_engram_revcheck::check_env(engram_rowstore[eg]->header.data(), path, engram_source_revision,
                        engram_source_sha256.empty() ? std::string() : engram_source_sha256[eg]);
                if (rc.v == deepseek41_engram_revcheck::verdict::mismatch) {
                    throw std::runtime_error(rc.msg);
                }
                if (rc.v != deepseek41_engram_revcheck::verdict::ok) {
                    LLAMA_LOG_WARN("%s: %s\n", __func__, rc.msg.c_str());
                }
                LLAMA_LOG_INFO("%s: engram layer %d reads %s (%" PRIu64 " rows, %s)\n", __func__, i, path.c_str(),
                               engram_rowstore[eg]->n_rows, engram_rowstore[eg]->direct ? "O_DIRECT" : "buffered");
            } else if (embd_w == nullptr) {
                throw std::runtime_error(format("%s is missing and LLAMA_ENGRAM_ROWFILE_DIR is not set", embd_name.c_str()));
            }
            const int64_t n_rows = (row_dir != nullptr && *row_dir)
                ? (int64_t) engram_rowstore[eg]->n_rows
                : embd_w->tensor->ne[1];

            // a row index is a bucket offset plus a hash, so the last bucket has to end inside
            uint64_t max_row = 0;
            for (int64_t b = 0; b < n_cols; ++b) {
                const size_t k = (size_t) eg*n_cols + b;
                max_row = std::max(max_row, engram_offsets[k] + engram_primes[k]);
            }
            if ((int64_t) max_row > n_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the engram buckets (%" PRIu64 ")",
                                                embd_name.c_str(), n_rows, max_row));
            }

            if (row_dir == nullptr || !*row_dir) {
                layer.engram_embd = create_tensor(tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i), {key_len, n_rows}, TENSOR_READ_LAZY);
            } else if (embd_w != nullptr) {
                create_tensor(tn(LLM_TENSOR_ENGRAM_EMBD, "weight", i), {key_len, embd_w->tensor->ne[1]}, TENSOR_SKIP);
            }
            layer.engram_wkv  = create_tensor(tn(LLM_TENSOR_ENGRAM_WKV,  "weight", i), {n_cols * key_len, n_embd * (hc_mult + 1)}, 0);
            layer.engram_q    = create_tensor(tn(LLM_TENSOR_ENGRAM_Q,    "weight", i), {n_embd, hc_mult}, 0);
            layer.engram_k    = create_tensor(tn(LLM_TENSOR_ENGRAM_K,    "weight", i), {n_embd, hc_mult}, 0);
        }

    }

    if (tiered_mode) {
        create_tiered_cache(ml);
    }

    // Work out which layer publishes the stream each layer reads. Only a source carries a
    // compressor, only an index key owner carries indexer_attn_k, and only an index source
    // carries indexer_attn_q_b, so the file itself says which layer plays which role.
    hparams.dsv41_kv_source.fill(-1);
    hparams.dsv41_index_key_source.fill(-1);
    hparams.dsv41_topk_source.fill(-1);

    int32_t last_kv_source    = -1;
    int32_t last_key_owner    = -1;
    int32_t last_index_source = -1;

    for (int i = 0; i < n_layer; ++i) {
        const auto & layer = layers[i];

        if (layer.attn_comp_wkv)    { last_kv_source    = i; }
        if (layer.indexer_attn_k)   { last_key_owner    = i; }
        if (layer.indexer_attn_q_b) { last_index_source = i; }

        if (hparams.dsv4_compress_ratios[i] == 0) {
            // pure sliding window, no compressed stream to read
            continue;
        }

        if (last_kv_source < 0 || last_key_owner < 0 || last_index_source < 0) {
            throw std::runtime_error(format("layer %d reads a compressed stream before any layer publishes one", i));
        }

        // the row layout of a stream follows the ratio it was compressed at, so a reader that
        // disagrees with its source would index into rows that stand for different positions
        if (hparams.dsv4_compress_ratios[i] != hparams.dsv4_compress_ratios[last_kv_source]) {
            throw std::runtime_error(format("layer %d compresses at ratio %u but reads layer %d, compressed at %u",
                                            i, hparams.dsv4_compress_ratios[i],
                                            last_kv_source, hparams.dsv4_compress_ratios[last_kv_source]));
        }

        hparams.dsv41_kv_source[i]        = last_kv_source;
        hparams.dsv41_index_key_source[i] = last_key_owner;
        hparams.dsv41_topk_source[i]      = last_index_source;
    }

    // The candidate mask is a per-row mask over the source's compressed rows, so the source must
    // run an indexer and every later index source must read rows laid out the same way (the
    // reference would fail to broadcast otherwise).
    if (hparams.dsv41_has_candidates()) {
        const int32_t cs = hparams.dsv41_candidate_source;
        if (!hparams.dsv41_is_index_source(cs) || hparams.dsv4_compress_ratios[cs] == 0) {
            throw std::runtime_error(format("candidate source layer %d is not an index source", cs));
        }
        for (int i = cs + 1; i < n_layer; ++i) {
            if (hparams.dsv41_is_index_source(i) &&
                hparams.dsv4_compress_ratios[i] != hparams.dsv4_compress_ratios[cs]) {
                throw std::runtime_error(format("index source %d compresses at ratio %u, candidate source %d at %u",
                                                i, hparams.dsv4_compress_ratios[i], cs, hparams.dsv4_compress_ratios[cs]));
            }
        }
        LLAMA_LOG_INFO("%s: candidate mask: layers after %d keep the top %u blocks of %u compressed rows\n", __func__,
                       cs, hparams.dsv41_candidate_topk_blocks, hparams.dsv41_candidate_block_size);
    }

    // a compressor with no gate only makes sense where there is nothing to pool
    for (int i = 0; i < n_layer; ++i) {
        if (hparams.dsv41_is_kv_source(i) && !layers[i].attn_comp_wgate && hparams.dsv4_compress_ratios[i] != 1) {
            throw std::runtime_error(format("layer %d compresses %u tokens per row but has no pooling gate",
                                            i, hparams.dsv4_compress_ratios[i]));
        }
    }
}

static double dsv41_env_f(const char * name, double def) {
    const char * e = getenv(name);
    return e && *e ? atof(e) : def;
}

// Pick resident or tiered mode for a file with tail pools, and the cache size k (G384_TIERED.md section 3).
// LLAMA_TIERED_SPAN=merge (tiered mode only): where the pool before the tail has the tail's ggml type for gate, up and
// down (same expert shape), the two pools form one tiered span [lo_prev, n_expert) with LLAMA_TIERED_K_MERGED slots;
// the previous pool is then not loaded. Default k = today's resident slots of the layer (previous pool + LLAMA_TIERED_K)
// minus LLAMA_TIERED_DEMOTE (16), so each merged layer holds 16 experts fewer than without the merge (with
// LLAMA_TIERED_K=72 this is span - 16).
void llama_model_deepseek41::setup_tiered(llama_model_loader & ml) {
    const char * mode_env = getenv("LLAMA_TIERED");
    const std::string mode = mode_env && *mode_env ? mode_env : "auto";
    if (mode != "auto" && mode != "on" && mode != "off") {
        throw std::runtime_error("LLAMA_TIERED must be auto, on or off, not '" + mode + "'");
    }
    const char * span_env = getenv("LLAMA_TIERED_SPAN");
    const std::string span = span_env && *span_env ? span_env : "off";
    if (span != "off" && span != "merge") {
        throw std::runtime_error("LLAMA_TIERED_SPAN must be off or merge, not '" + span + "'");
    }
    const char * miss_env = getenv("LLAMA_TIERED_MISS");
    const std::string miss = miss_env && *miss_env ? miss_env : "fetch";  // exact by default (owner 12-21); mask = lossy, faster
    if (miss != "mask" && miss != "fetch") {
        throw std::runtime_error("LLAMA_TIERED_MISS must be mask or fetch, not '" + miss + "'");
    }

    const uint32_t n_main = hparams.n_layer();
    auto pool_meta = [&](llm_tensor t, uint32_t p, uint32_t il) -> const ggml_tensor * {
        return ml.require_tensor_meta(tn(t, ("pool" + std::to_string(p) + ".weight").c_str(), il).str());
    };
    static const llm_tensor projs[3] = {LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_UP_EXPS, LLM_TENSOR_FFN_DOWN_EXPS};

    // bytes of the tail pools and of one cache slot over all tiered layers; per layer: slot bytes, tail size,
    // whether the previous pool can merge, and the merged span
    size_t tail_bytes = 0, per_k = 0;
    int    n_tail = 0;
    std::vector<size_t>  slot_b(n_main, 0);
    std::vector<int>     nt_l(n_main, 0), span_l(n_main, 0);
    std::vector<uint8_t> can_merge(n_main, 0);
    std::vector<size_t>  prev_b(n_main, 0);
    for (uint32_t il = 0; il < n_main; ++il) {
        const uint32_t p = expert_tiered_pool[il];
        if (p == 0xFFFFFFFFu) {
            continue;
        }
        const auto & b = expert_pool_bounds[il];
        const int nt = (int) (b[p + 1] - b[p]);
        if (span == "off" && n_tail != 0 && nt != n_tail) {
            throw std::runtime_error("tiered pools of different sizes are not supported");
        }
        n_tail = std::max(n_tail, nt);
        nt_l[il] = nt;
        for (auto t : projs) {
            const ggml_tensor * meta = pool_meta(t, p, il);
            tail_bytes  += ggml_nbytes(meta);
            per_k       += ggml_nbytes(meta) / nt;
            slot_b[il]  += ggml_nbytes(meta) / nt;
        }
        if (span == "merge" && p >= 1) {
            const int np = (int) (b[p] - b[p - 1]);
            bool ok = true;
            size_t pb = 0;
            for (auto t : projs) {
                const ggml_tensor * mt = pool_meta(t, p, il);
                const ggml_tensor * mp = pool_meta(t, p - 1, il);
                ok = ok && mp->type == mt->type && mp->ne[0] == mt->ne[0] && mp->ne[1] == mt->ne[1] &&
                     mp->ne[2] == np && ggml_nbytes(mp) / np == ggml_nbytes(mt) / nt;
                pb += ggml_nbytes(mp);
            }
            if (ok) {
                can_merge[il] = 1;
                prev_b[il]    = pb;
                span_l[il]    = (int) (b[p + 1] - b[p - 1]);
            }
        }
    }

    // free memory of the devices that hold the layers (host RAM when nothing is offloaded)
    size_t free_mem = 0;
    if (n_gpu_layers() > 0) {
        for (const auto & d : devices) {
            if (d.is_meta) {
                continue;
            }
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d.dev, &f, &t);
            free_mem += f;
        }
    }
    if (free_mem == 0) {
        if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            size_t t = 0;
            ggml_backend_dev_memory(cpu, &free_mem, &t);
        }
    }

    const double GiB     = 1024.0 * 1024.0 * 1024.0;
    const double reserve = dsv41_env_f("LLAMA_TIERED_RESERVE_GIB", 8.0) * GiB;
    const double staging = dsv41_env_f("LLAMA_TIERED_STAGING_MB", 256.0) * 1024.0 * 1024.0;
    const bool   fits    = (double) free_mem >= (double) ml.n_bytes + reserve;

    tiered_mode = mode == "on" || (mode == "auto" && !fits);
    LLAMA_LOG_INFO("%s: tail pools %.2f GiB of %.2f GiB, free %.2f GiB, reserve %.1f GiB -> %s mode (LLAMA_TIERED=%s)\n",
                   __func__, tail_bytes / GiB, ml.n_bytes / GiB, free_mem / GiB, reserve / GiB,
                   tiered_mode ? "tiered" : "resident", mode.c_str());
    if (!tiered_mode) {
        return;
    }

    tiered_merged.assign(n_main, 0);
    tiered_k_layer.assign(n_main, 0);
    tiered_miss_fetch = miss == "fetch";
    tiered_n_ovf      = 0;

    // LLAMA_TIERED_MISS=fetch: size the shared overflow cache (default: the largest span - k over the tiered layers,
    // so any ubatch fits exactly) and check it against the room left after the caches
    auto finish_miss = [&](double cache_bytes, size_t not_loaded) {
        if (!tiered_miss_fetch) {
            return;
        }
        int    o_def  = 0;
        size_t slot_max = 0;
        for (uint32_t il = 0; il < n_main; ++il) {
            if (expert_tiered_pool[il] == 0xFFFFFFFFu) {
                continue;
            }
            const int sp = tiered_merged[il] ? span_l[il] : nt_l[il];
            if (tiered_k_layer[il] <= 0) {
                throw std::runtime_error(format("LLAMA_TIERED_MISS=fetch needs at least one cache slot (layer %u has k 0)", il));
            }
            o_def    = std::max(o_def, sp - tiered_k_layer[il]);
            slot_max = std::max(slot_max, slot_b[il]);
        }
        const char * oe = getenv("LLAMA_TIERED_OVERFLOW");
        tiered_n_ovf = oe && *oe ? std::max(0, atoi(oe)) : o_def;
        const double ovf_bytes = (double) tiered_n_ovf * (double) slot_max;
        if (!ml.no_alloc) {
            const double room = (double) free_mem - (double) (ml.n_bytes - not_loaded) - reserve - staging;
            if (cache_bytes + ovf_bytes > room) {
                if (dsv41_env_f("LLAMA_TIERED_STRICT", 1) != 0) {
                    throw std::runtime_error(format("tiered: the caches (%.2f GiB) plus the fetch overflow (%d slots, %.2f GiB) "
                                                    "do not fit in %.2f GiB; lower LLAMA_TIERED_K / LLAMA_TIERED_K_MERGED, or "
                                                    "LLAMA_TIERED_OVERFLOW with a smaller n_ubatch, or set LLAMA_TIERED_STRICT=0",
                                                    cache_bytes / GiB, tiered_n_ovf, ovf_bytes / GiB, room / GiB));
                }
                LLAMA_LOG_WARN("%s: the fetch overflow (%.2f GiB) does not fit the reserve; kept (exactness)\n",
                               __func__, ovf_bytes / GiB);
            }
        }
        LLAMA_LOG_INFO("%s: LLAMA_TIERED_MISS=fetch: exact routing, misses read before the layer runs; overflow %d slots "
                       "(%.2f GiB, default %d)\n", __func__, tiered_n_ovf, ovf_bytes / GiB, o_def);
    };

    if (span == "off") {
        // the original single-k path
        const int k_req = std::min(n_tail, std::max(0, (int) dsv41_env_f("LLAMA_TIERED_K", 16)));
        int k = k_req;
        if (!ml.no_alloc && k > 0) {
            const double room = (double) free_mem - (double) (ml.n_bytes - tail_bytes) - reserve - staging;
            const int k_fit = room <= 0 ? 0 : (int) std::min<double>(n_tail, std::floor(room / (double) per_k));
            if (k_fit < k_req) {
                if (dsv41_env_f("LLAMA_TIERED_STRICT", 1) != 0) {
                    throw std::runtime_error(format("tiered: k %d does not fit (room for %d slots, %.2f GiB per slot); "
                                                    "lower LLAMA_TIERED_K or LLAMA_TIERED_RESERVE_GIB, or set LLAMA_TIERED_STRICT=0",
                                                    k_req, k_fit, per_k / GiB));
                }
                LLAMA_LOG_WARN("%s: k clamped from %d to %d by free memory\n", __func__, k_req, k_fit);
                k = k_fit;
            }
        }
        tiered_k = k;
        for (uint32_t il = 0; il < n_main; ++il) {
            if (expert_tiered_pool[il] != 0xFFFFFFFFu) {
                tiered_k_layer[il] = k;
            }
        }
        LLAMA_LOG_INFO("%s: tiered k = %d of %d tail experts per layer (%.2f GiB cache)\n", __func__, k, n_tail, k * per_k / GiB);
        finish_miss((double) k * (double) per_k, tail_bytes);
        return;
    }

    // merged span: per-layer k. Unmerged layers: LLAMA_TIERED_K; merged layers: LLAMA_TIERED_K_MERGED, default
    // (previous pool + LLAMA_TIERED_K) - LLAMA_TIERED_DEMOTE. Each is clamped to [0, span of that layer].
    const int  k_env    = std::max(0, (int) dsv41_env_f("LLAMA_TIERED_K", 16));
    const int  demote   = std::max(0, (int) dsv41_env_f("LLAMA_TIERED_DEMOTE", 16));
    const bool merge_single = dsv41_env_f("LLAMA_TIERED_MERGE_SINGLE", 0) != 0;
    const char * kme    = getenv("LLAMA_TIERED_K_MERGED");
    const bool k_m_set  = kme && *kme;
    const int  k_m_env  = k_m_set ? std::max(0, atoi(kme)) : 0;

    size_t skipped = tail_bytes;   // file bytes that are not loaded as weights
    double need    = 0;            // cache bytes at the requested k
    int n_merged = 0, k_m_lo = 0, k_m_hi = 0, span_lo = 0, span_hi = 0, n_single = 0;
    for (uint32_t il = 0; il < n_main; ++il) {
        if (expert_tiered_pool[il] == 0xFFFFFFFFu) {
            continue;
        }
        int k;
        // Guard: a merge whose previous pool starts at expert 0 leaves the layer one pool. That layer (bounds [0,312,384])
        // gives wrong output in fetch mode unless its ffn_moe_pool_sum is kept as a graph output; cause still open (not PDL,
        // not CUDA graphs, not fusion; bytes and slot maps verified). Such a layer stays plain tiered unless
        // LLAMA_TIERED_MERGE_SINGLE=1.
        if (can_merge[il] && !merge_single && expert_pool_bounds[il][expert_tiered_pool[il] - 1] == 0) {
            can_merge[il] = 0;
            ++n_single;
            LLAMA_LOG_WARN("%s: layer %u: merge skipped, would leave a single pool (LLAMA_TIERED_MERGE_SINGLE=1 to merge)\n",
                           __func__, il);
        }
        if (can_merge[il]) {
            tiered_merged[il] = 1;
            skipped += prev_b[il];
            const int sp = span_l[il];
            // today's resident slots of this layer = the previous pool + the plain cache; demote 16 of them
            const int today = (sp - nt_l[il]) + std::min(nt_l[il], k_env);
            k = std::min(sp, k_m_set ? k_m_env : std::max(0, today - demote));
            k_m_lo  = n_merged ? std::min(k_m_lo, k)   : k;
            k_m_hi  = n_merged ? std::max(k_m_hi, k)   : k;
            span_lo = n_merged ? std::min(span_lo, sp) : sp;
            span_hi = n_merged ? std::max(span_hi, sp) : sp;
            ++n_merged;
        } else {
            k = std::min(nt_l[il], k_env);
        }
        tiered_k_layer[il] = k;
        need += (double) k * (double) slot_b[il];
    }

    if (!ml.no_alloc && need > 0) {
        const double room = (double) free_mem - (double) (ml.n_bytes - skipped) - reserve - staging;
        if (need > room) {
            if (dsv41_env_f("LLAMA_TIERED_STRICT", 1) != 0) {
                throw std::runtime_error(format("tiered: the merged-span caches need %.2f GiB, room is %.2f GiB; lower "
                                                "LLAMA_TIERED_K_MERGED / raise LLAMA_TIERED_DEMOTE, lower LLAMA_TIERED_K or "
                                                "LLAMA_TIERED_RESERVE_GIB, or set LLAMA_TIERED_STRICT=0",
                                                need / GiB, room / GiB));
            }
            // scale every layer's k by the same factor (with one k for all layers this is floor(room / per_k))
            const double f = room <= 0 ? 0.0 : room / need;
            for (uint32_t il = 0; il < n_main; ++il) {
                tiered_k_layer[il] = (int) std::floor((double) tiered_k_layer[il] * f);
            }
            LLAMA_LOG_WARN("%s: every tiered k scaled by %.3f by free memory (%.2f GiB needed, %.2f GiB room)\n",
                           __func__, f, need / GiB, room / GiB);
        }
    }

    double cache = 0;
    tiered_k = 0;
    bool first_plain = true;
    n_merged = 0;
    for (uint32_t il = 0; il < n_main; ++il) {
        if (expert_tiered_pool[il] == 0xFFFFFFFFu) {
            continue;
        }
        cache += (double) tiered_k_layer[il] * (double) slot_b[il];
        if (tiered_merged[il]) {
            k_m_lo = n_merged ? std::min(k_m_lo, tiered_k_layer[il]) : tiered_k_layer[il];
            k_m_hi = n_merged ? std::max(k_m_hi, tiered_k_layer[il]) : tiered_k_layer[il];
            ++n_merged;
        } else if (first_plain) {
            tiered_k = tiered_k_layer[il];
            first_plain = false;
        }
    }
    LLAMA_LOG_INFO("%s: LLAMA_TIERED_SPAN=merge: %d merged layers (span %d..%d experts, k %d..%d, %.2f GiB not loaded as "
                   "weights), %d single-pool merges skipped, plain tiered k = %d; %.2f GiB cache in all\n", __func__, n_merged,
                   span_lo, span_hi, k_m_lo, k_m_hi, (skipped - tail_bytes) / GiB, n_single, tiered_k, cache / GiB);
    finish_miss(cache, skipped);
}

// Build the slot caches on the buffer type of each layer's resident experts and start the fetch threads.
void llama_model_deepseek41::create_tiered_cache(llama_model_loader & ml) {
    auto rt = std::make_shared<deepseek41_tiered>();
    rt->n_expert = (int) hparams.n_expert;
    rt->layer_of.assign(hparams.n_layer(), -1);
    rt->miss_fetch = tiered_miss_fetch;
    rt->verify     = (int) dsv41_env_f("LLAMA_TIERED_VERIFY", 0);
    // debug: LLAMA_TIERED_DUMP (file of per-layer MoE tensors) and LLAMA_TIERED_KEEP (only mark kinds as graph outputs)
    if (const char * kp = getenv("LLAMA_TIERED_KEEP"); kp && *kp) {
        std::string ks = kp;
        size_t at = 0;
        while (at <= ks.size()) {
            const size_t c = std::min(ks.find(',', at), ks.size());
            const std::string kind = ks.substr(at, c - at);
            const int bit = deepseek41_tiered::dump_kind(kind.c_str());
            if (bit < 0) {
                throw std::runtime_error("LLAMA_TIERED_KEEP: unknown kind '" + kind + "' (ffn_in, topk, weights, maps, pool_ids, "
                                         "pool_down, pool_weighted, pool_sum, moe_out)");
            }
            rt->keep_mask |= 1u << bit;
            at = c + 1;
        }
    }
    const char * dp = getenv("LLAMA_TIERED_DUMP");
    if ((dp && *dp) || rt->keep_mask) {
        rt->dump_max_tokens = (int) dsv41_env_f("LLAMA_TIERED_DUMP_MAX_TOKENS", 16);
        if (const char * lr = getenv("LLAMA_TIERED_DUMP_LAYERS"); lr && *lr) {
            int a = 0, b = 0;
            const int n = sscanf(lr, "%d-%d", &a, &b);
            if (n < 1 || a < 0 || (n == 2 && b < a)) {
                throw std::runtime_error(std::string("LLAMA_TIERED_DUMP_LAYERS must be \"a-b\" or \"a\", not ") + lr);
            }
            rt->dump_lo = a;
            rt->dump_hi = n == 2 ? b : a;
        }
    }
    if (dp && *dp && !ml.no_alloc) {
        rt->dump_f = fopen(dp, "wb");
        if (!rt->dump_f) {
            throw std::runtime_error(std::string("tiered: cannot open LLAMA_TIERED_DUMP file ") + dp);
        }
        rt->dump_n = (int) dsv41_env_f("LLAMA_TIERED_DUMP_N", 2);
    }
    if (rt->dump_f || rt->keep_mask) {
        LLAMA_LOG_INFO("%s: LLAMA_TIERED_DUMP=%s LLAMA_TIERED_KEEP=%s: layers %d-%d, ubatches of <= %d tokens, %d forwards dumped\n",
                       __func__, dp ? dp : "", getenv("LLAMA_TIERED_KEEP") ? getenv("LLAMA_TIERED_KEEP") : "",
                       rt->dump_lo, rt->dump_hi, rt->dump_max_tokens, rt->dump_f ? rt->dump_n : 0);
    }

    std::map<ggml_backend_buffer_type_t, ggml_context *> ctx_of;
    auto buft_of = [&](const ggml_tensor * t) -> ggml_backend_buffer_type_t {
        for (auto & [key, ctx] : ml.ctx_map) {
            if (ggml_get_tensor(ctx.get(), ggml_get_name(t)) == t) {
                return key.buft;
            }
        }
        throw std::runtime_error(std::string("tiered: no buffer type for ") + ggml_get_name(t));
    };

    static const llm_tensor projs[deepseek41_tiered::N_PROJ] = {LLM_TENSOR_FFN_GATE_EXPS, LLM_TENSOR_FFN_UP_EXPS, LLM_TENSOR_FFN_DOWN_EXPS};

    std::vector<std::vector<int>> warm;   // per tiered layer: rows to preload (merged span: the previous pool)
    std::vector<ggml_backend_buffer_type_t> buft_l;   // per tiered layer: buffer type of its cache
    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        const uint32_t p = expert_tiered_pool[il];
        if (p == 0xFFFFFFFFu) {
            continue;
        }
        const bool merged = il < tiered_merged.size() && tiered_merged[il];
        const uint32_t p0 = merged ? p - 1 : p;   // first pool of the tiered span
        const int k_l = il < tiered_k_layer.size() ? tiered_k_layer[il] : tiered_k;
        auto & pools = expert_pools.at(il);
        GGML_ASSERT(p < pools.size() && p >= 1);
        deepseek41_tiered::layer ly;
        ly.il     = (int) il;
        ly.pool   = (int) p0;
        ly.lo     = pools[p0].lo;
        ly.n_tail = pools[p].hi - pools[p0].lo;
        ly.k      = std::min(k_l, ly.n_tail);
        ly.merged = merged;

        // the cache goes where the layer's resident experts are: its first pool outside the span; a span that
        // covers every pool falls back to the layer's shared expert
        const ggml_tensor * home = p0 > 0 ? pools[0].gate : layers[il].ffn_gate_shexp;
        GGML_ASSERT(home != nullptr);
        const ggml_backend_buffer_type_t buft = buft_of(home);
        ggml_context *& ctx = ctx_of[buft];
        if (ly.k > 0 && ctx == nullptr) {
            ggml_init_params ip = { ggml_tensor_overhead() * (3 * hparams.n_layer() + 3) + 1024, nullptr, true };
            ctx = ggml_init(ip);
            rt->ctxs.push_back(ctx);
        }

        // one source per pool of the span; all share the expert slice size and type of the tail pool
        ggml_type type[deepseek41_tiered::N_PROJ] = {};
        for (uint32_t q = p0; q <= p; ++q) {
            deepseek41_tiered::source sr;
            sr.lo = pools[q].lo - ly.lo;
            sr.n  = pools[q].hi - pools[q].lo;
            bool aligned = true;
            for (int i_proj = 0; i_proj < deepseek41_tiered::N_PROJ; ++i_proj) {
                const std::string name = tn(projs[i_proj], ("pool" + std::to_string(q) + ".weight").c_str(), il).str();
                const auto & w = ml.require_weight(name.c_str());
                if (w.idx >= ml.file_paths.size() || ml.file_paths[w.idx].empty()) {
                    throw std::runtime_error("tiered: the model was not opened from a path, the tail cannot be read");
                }
                const size_t part = ggml_nbytes(w.tensor) / sr.n;
                if (q == p0) {
                    ly.part[i_proj] = part;
                    type[i_proj]    = w.tensor->type;
                } else if (part != ly.part[i_proj] || w.tensor->type != type[i_proj]) {
                    // setup_tiered only merges pools of equal type and expert shape
                    throw std::runtime_error(format("tiered: layer %u pool %u does not match the span (%s)", il, q, name.c_str()));
                }
                sr.file[i_proj] = (int) w.idx;   // split GGUF: each projection may sit in its own shard
                sr.off[i_proj] = w.offs;
                aligned = aligned && w.offs % 4096 == 0 && part % 4096 == 0;
                if (ly.k > 0 && q == p) {
                    ggml_tensor * c = ggml_new_tensor_3d(ctx, w.tensor->type, w.tensor->ne[0], w.tensor->ne[1], ly.k);
                    ggml_format_name(c, "blk.%u.%s.tiered_cache", il,
                                     projs[i_proj] == LLM_TENSOR_FFN_GATE_EXPS ? "ffn_gate_exps" :
                                     projs[i_proj] == LLM_TENSOR_FFN_UP_EXPS   ? "ffn_up_exps"   : "ffn_down_exps");
                    ly.cache[i_proj] = c;
                }
            }
            sr.direct = aligned;
            if (merged && !aligned) {
                LLAMA_LOG_WARN("%s: layer %u pool %u is not 4 KiB aligned: its experts are read buffered (page cache)\n",
                               __func__, il, q);
            }
            ly.src_of.resize((size_t) sr.lo + sr.n, (uint8_t) ly.srcs.size());
            ly.srcs.push_back(sr);
        }
        GGML_ASSERT((int) ly.src_of.size() == ly.n_tail);

        // LLAMA_TIERED_VERIFY: the pools left resident in this layer, to check offs + j * slice against the loaded bytes
        for (uint32_t q = 0; rt->verify > 0 && q < p0; ++q) {
            if (!pools[q].gate || !pools[q].up || !pools[q].down) {
                continue;
            }
            deepseek41_tiered::rcheck rc;
            rc.il = (int) il;
            rc.q  = (int) q;
            rc.n  = pools[q].hi - pools[q].lo;
            const ggml_tensor * ts[deepseek41_tiered::N_PROJ] = {pools[q].gate, pools[q].up, pools[q].down};
            for (int i_proj = 0; i_proj < deepseek41_tiered::N_PROJ; ++i_proj) {
                const auto & w = ml.require_weight(ggml_get_name(ts[i_proj]));
                rc.t[i_proj]    = ts[i_proj];
                rc.off[i_proj]  = w.offs;
                rc.file[i_proj] = (int) w.idx;
                rc.part[i_proj] = ggml_nbytes(w.tensor) / rc.n;
            }
            rt->rchecks.push_back(rc);
        }

        std::vector<uint8_t> is_tail(hparams.n_expert, 0);
        for (int e = ly.lo; e < ly.lo + ly.n_tail; ++e) {
            is_tail[e] = 1;
        }
        ly.lru = deepseek41_tiered_lru(std::move(is_tail), ly.k);

        // warm start (ignored when every layer is fixed: warm_fill_all): a layer whose cache holds its whole span
        // gets every row; a merged span gets the previous pool's experts (resident until now), in id order, up to k.
        // With LLAMA_TIERED_SPAN=off a full cache means every layer is fixed, so this list stays unused there.
        std::vector<int> rows;
        if (ly.k > 0 && ly.k == ly.n_tail) {
            for (int j = 0; j < ly.n_tail; ++j) {
                rows.push_back(ly.lo + j);
            }
        } else if (merged && ly.k > 0) {
            const int n_prev = pools[p0].hi - pools[p0].lo;
            for (int j = 0; j < std::min(n_prev, ly.k); ++j) {
                rows.push_back(ly.lo + j);
            }
        }

        if (ly.k > 0) {
            pools[p].lo   = ly.lo;
            pools[p].gate = ly.cache[0];
            pools[p].up   = ly.cache[1];
            pools[p].down = ly.cache[2];
            if (merged) {
                pools.erase(pools.begin() + p0);   // its experts are now rows of the span
            }
        } else {
            // k == 0: the router masks every expert of the span, no pool runs
            pools.erase(pools.begin() + p0, pools.begin() + p + 1);
            if (pools.empty()) {
                throw std::runtime_error(format("tiered: layer %u has no resident pool and no cache slots; raise "
                                                "LLAMA_TIERED_K_MERGED", il));
            }
        }
        rt->layer_of[il] = (int) rt->layers.size();
        rt->layers.push_back(std::move(ly));
        warm.push_back(std::move(rows));
        buft_l.push_back(buft);
    }
    rt->k     = 0;
    rt->fixed = true;
    for (const auto & ly : rt->layers) {
        rt->k     = std::max(rt->k, ly.k);
        rt->fixed = rt->fixed && ly.k == ly.n_tail;
    }
    for (size_t li = 0; li < rt->layers.size(); ++li) {
        rt->layers[li].rt = rt.get();   // stable from here on: layers is not resized again
        rt->layers[li].li = (int) li;
    }

    // LLAMA_TIERED_MISS=fetch: one overflow cache per buffer type, shared by every tiered layer on it (same expert
    // type and shape required). Not needed when every expert is cached (fixed).
    if (rt->miss_fetch && !rt->fixed && tiered_n_ovf > 0) {
        rt->n_ovf = tiered_n_ovf;
        std::map<ggml_backend_buffer_type_t, std::array<ggml_tensor *, deepseek41_tiered::N_PROJ>> ovf_of;
        for (size_t li = 0; li < rt->layers.size(); ++li) {
            auto & ly = rt->layers[li];
            GGML_ASSERT(ly.cache[0] != nullptr);
            auto it = ovf_of.find(buft_l[li]);
            if (it == ovf_of.end()) {
                std::array<ggml_tensor *, deepseek41_tiered::N_PROJ> o = {};
                ggml_context * ctx = ctx_of.at(buft_l[li]);
                for (int i_proj = 0; i_proj < deepseek41_tiered::N_PROJ; ++i_proj) {
                    const ggml_tensor * c = ly.cache[i_proj];
                    o[i_proj] = ggml_new_tensor_3d(ctx, c->type, c->ne[0], c->ne[1], rt->n_ovf);
                    ggml_format_name(o[i_proj], "tiered_overflow.%d.%s", (int) ovf_of.size(),
                                     i_proj == 0 ? "ffn_gate_exps" : i_proj == 1 ? "ffn_up_exps" : "ffn_down_exps");
                }
                it = ovf_of.emplace(buft_l[li], o).first;
            }
            for (int i_proj = 0; i_proj < deepseek41_tiered::N_PROJ; ++i_proj) {
                const ggml_tensor * c = ly.cache[i_proj];
                const ggml_tensor * o = it->second[i_proj];
                if (o->type != c->type || o->ne[0] != c->ne[0] || o->ne[1] != c->ne[1]) {
                    throw std::runtime_error(format("tiered: layer %d experts differ in type or shape from the shared "
                                                    "overflow cache; LLAMA_TIERED_MISS=fetch needs one expert format per device",
                                                    ly.il));
                }
                ly.ovf[i_proj] = it->second[i_proj];
            }
        }
    }

    for (auto & [buft, ctx] : ctx_of) {
        if (ctx == nullptr) {
            continue;
        }
        ggml_backend_buffer_t buf;
        if (ml.no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, 0);
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        }
        if (buf == nullptr) {
            throw std::runtime_error(format("tiered: cannot allocate the slot cache in %s", ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (rt->miss_fetch && !ml.no_alloc) {
            // out-of-pool pairs read slot 0 of the cache and of the overflow with weight 0: keep never-written slots
            // finite (zero IQ1_M blocks decode to 0) instead of whatever the allocation held
            ggml_backend_buffer_clear(buf, 0);
        }
        rt->bufs.push_back(buf);
        LLAMA_LOG_INFO("%s: slot cache %s %.2f MiB\n", __func__, ggml_backend_buft_name(buft),
                       ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0);
    }

    if (!ml.no_alloc) {
        rt->open_files(ml.file_paths);
        if (rt->fixed) {
            rt->warm_fill_all();
            LLAMA_LOG_INFO("%s: k = %d: every tail expert cached at load\n", __func__, rt->k);
        } else {
            rt->start((int) dsv41_env_f("LLAMA_TIERED_IO_THREADS", 8),
                      (size_t) (dsv41_env_f("LLAMA_TIERED_STAGING_MB", 256.0) * 1024 * 1024));
            long n_warm = 0;
            for (size_t li = 0; li < warm.size(); ++li) {
                if (!warm[li].empty()) {
                    rt->preload((int) li, warm[li]);
                    n_warm += (long) warm[li].size();
                }
            }
            if (n_warm > 0) {
                const auto t0 = std::chrono::steady_clock::now();
                rt->commit(/* count */ false);
                LLAMA_LOG_INFO("%s: merged spans warm-started with %ld experts in %.1f s\n", __func__, n_warm,
                               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        }
    }
    tiered = std::move(rt);
}

std::unique_ptr<llm_graph_context> llama_model_deepseek41::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// Engram n-gram hash: each token gathers n_cols rows of this layer's table.
//   rolling_i = (t[0]*m[0]) ^ ... ^ (t[i]*m[i]);  row = rolling_i % prime[i][h] + offset[i][h]
// The hash runs host-side because ggml has no 64 bit integers and no xor. Look-back stops at the
// start of the sequence, and the compressed token map folds case and accents together first.
class llm_graph_input_engram : public llm_graph_input_i {
public:
    llm_graph_input_engram(const llama_model_deepseek41 & pmodel,
                           const llama_kv_cache_dsv4_raw_context * mctx,
                           int eg) : pmodel(pmodel), mctx(mctx), eg(eg) {}
    virtual ~llm_graph_input_engram() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx)->get_raw();
        const int64_t n_cols = (pmodel.hparams.engram_max_ngram_size - 1) * pmodel.hparams.engram_n_head;
        return rows ? rows->ne[0] == n_cols * params.ubatch.n_tokens
                    : emb->ne[1]  == params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [n_cols * n_tokens], GGUF table
    ggml_tensor * emb  = nullptr;   // F32 [key_len * n_cols, n_tokens], filled from the row store

    const llama_model_deepseek41 & pmodel;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_dsv4_raw_context * mctx;

    // which engram layer this is, so the right multipliers and buckets are used
    const int eg;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_engram::set_input(const llama_ubatch * ubatch) {
    const auto & hp = pmodel.hparams;

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hp.engram_max_ngram_size;
    const int64_t n_heads  = hp.engram_n_head;
    const int64_t n_cols   = (n_gram - 1) * n_heads;
    const int64_t n_prev   = n_gram - 1;

    const uint64_t * mult = pmodel.engram_multipliers.data() + (size_t) eg*n_gram;
    const uint64_t * prime = pmodel.engram_primes.data()  + (size_t) eg*n_cols;
    const uint64_t * offset = pmodel.engram_offsets.data() + (size_t) eg*n_cols;

    // embd (image) ubatches never get here, the graph skips the engram for them; pad covers
    // out-of-range ids and blocked look-back
    const int32_t pad = (int32_t) pmodel.engram_pad_id;
    auto map_of = [&](llama_token t) -> uint64_t {
        if (t < 0 || (size_t) t >= pmodel.engram_token_map.size()) {
            return (uint64_t) pad;
        }
        return (uint64_t) pmodel.engram_token_map[t];
    };

    std::vector<int32_t> idx(n_cols * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "engram n-gram lookups do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // look-back stops at the start of the sequence; everything from there on reads as padding
        std::vector<uint64_t> ctx(n_gram);
        ctx[0] = ubatch->token ? map_of(ubatch->token[i]) : (uint64_t) pad;
        bool blocked = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = blocked ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            blocked = blocked || t < 0;
            ctx[s] = blocked ? (uint64_t) pad : map_of(t);
        }

        // compressed ids stay under 2^17 and the multipliers under 2^37, so no product overflows
        uint64_t rolling = ctx[0] * mult[0];
        for (int64_t s = 1; s < n_gram; ++s) {
            rolling ^= ctx[s] * mult[s];

            for (int64_t h = 0; h < n_heads; ++h) {
                const int64_t b = (s - 1)*n_heads + h;
                idx[i*n_cols + b] = (int32_t) (rolling % prime[b] + offset[b]);
            }
        }
    }

    if (emb != nullptr) {
        const auto & store = *pmodel.engram_rowstore[eg];
        std::vector<float> host(idx.size() * store.key_len);
        store.gather(idx.data(), idx.size(), host.data());
        ggml_backend_tensor_set(emb, host.data(), 0, host.size()*sizeof(float));
        return;
    }
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

ggml_tensor * llama_model_deepseek41::graph::build_inp_engram(
        const llama_model & model,
        int il) {
    const auto & pmodel = static_cast<const llama_model_deepseek41 &>(model);

    const int64_t n_cols  = (hparams.engram_max_ngram_size - 1) * hparams.engram_n_head;
    const int64_t key_len = hparams.engram_key_length;

    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_engram>(pmodel, mctx_cur->get_raw(), pmodel.engram_index(il));

    const int eg = pmodel.engram_index(il);
    if (!pmodel.engram_rowstore.empty() && pmodel.engram_rowstore[eg]) {
        // rows arrive already dequantized (fp8 * e8m0, rounded to bf16 as the reference does)
        inp->emb = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, key_len * n_cols, n_tokens);
        ggml_set_input(inp->emb);
        ggml_tensor * emb = inp->emb;
        res->add_input(std::move(inp));
        cb(emb, "engram_embd", il);
        return emb;
    }

    inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols * n_tokens);
    ggml_set_input(inp->rows);
    ggml_tensor * rows = inp->rows;
    res->add_input(std::move(inp));

    // gather then flatten, laying the buckets out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.layers[il].engram_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, key_len * n_cols, n_tokens);
    cb(emb, "engram_embd", il);

    return emb;
}

ggml_tensor * llama_model_deepseek41::graph::build_engram(
        const llama_model & model,
        ggml_tensor * x,
        ggml_tensor * emb,
        int il) const {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc*n_embd;
    const int64_t nt     = x->ne[2];

    // one projection makes a key per hc copy plus one value they all share
    ggml_tensor * kv = build_lora_mm(model.layers[il].engram_wkv, emb);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, hc_dim, nt, kv->nb[1], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_2d(ctx0, kv, n_embd, nt, kv->nb[1], hc_dim*kv->nb[0]));

    // The gate scales reach ggml_mul, which takes only f32, and a file quantized before
    // llama-quant.cpp learned to skip them carries them quantized. get_rows dequantizes.
    auto as_f32 = [&](ggml_tensor * w) {
        if (w->type == GGML_TYPE_F32) {
            return w;
        }
        ggml_tensor * ids = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) w->ne[1], 1.0f), GGML_TYPE_I32);
        return ggml_get_rows(ctx0, w, ids);
    };

    // normalized per (token, hc copy) over n_embd, not jointly over the copies. The reference
    // keeps engram_q and engram_k apart but only ever uses their product, so applying one to each
    // side of the dot product gives the same result.
    auto grouped_norm = [&](ggml_tensor * t, ggml_tensor * w) {
        t = ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
        t = ggml_rms_norm(ctx0, t, norm_rms_eps);
        t = ggml_reshape_2d(ctx0, t, hc_dim, nt);
        t = ggml_mul(ctx0, t, ggml_reshape_2d(ctx0, w, hc_dim, 1));
        return ggml_reshape_3d(ctx0, t, n_embd, hc, nt);
    };

    ggml_tensor * k = grouped_norm(key, as_f32(model.layers[il].engram_k));
    ggml_tensor * q = grouped_norm(x,   as_f32(model.layers[il].engram_q));

    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, k, q));
    s = ggml_scale(ctx0, s, 1.0f/sqrtf((float) n_embd));

    // signed square root before the sigmoid, matching the training kernel.
    // The reference uses copysign, which treats +0 as positive where ggml_sgn gives 0, so a dot
    // product of exactly zero gates 0.5 here against 0.50025 there. qwen4exp's PLE gate is built
    // the same way.
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "engram_gate", il);

    // the value is shared across the copies, only the gate differs
    ggml_tensor * v = ggml_reshape_3d(ctx0, value, n_embd, 1, nt);
    v = ggml_repeat_4d(ctx0, v, n_embd, hc, nt, 1);

    return ggml_add(ctx0, x, ggml_mul(ctx0, v, gate));
}

// Rope settings for one layer. A layer that reads a compressed stream rotates with the
// compressor's base and YaRN; a plain sliding window layer rotates with the model's.
struct dsv41_rope_cfg {
    float   base;
    float   scale;
    float   ext_factor;
    float   attn_factor;
    float   beta_fast;
    float   beta_slow;
    int32_t n_ctx_orig;
};

dsv41_rope_cfg llama_model_deepseek41::graph::rope_cfg(int il) const {
    if (hparams.dsv4_compress_ratios[il] == 0) {
        return { freq_base, 1.0f, 0.0f, dsv4_rope_attn_factor(1.0f, 0.0f), 0.0f, 0.0f, 0 };
    }

    return {
        hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
        dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow, n_ctx_orig,
    };
}

// Undo the rotation the query carried into attention, then the grouped output projection. wo_a is
// block diagonal over groups, each projecting only its own heads, hence a batched mul_mat.
ggml_tensor * llama_model_deepseek41::graph::build_attention_tail(
        const llama_model & model,
        ggml_tensor * out,
        ggml_tensor * inp_pos,
        int64_t nt,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t n_embd_head_nope = n_embd_head - n_embd_head_rope;
    const int64_t n_groups         = hparams.dsv4_o_group_count;
    const int64_t o_lora_rank      = hparams.dsv4_o_lora_rank;
    const int64_t o_group_dim      = (n_head/n_groups)*n_embd_head;

    const dsv41_rope_cfg rc = rope_cfg(il);

    out = ggml_reshape_3d(ctx0, out, n_embd_head, n_head, nt);
    out = ggml_rope_ext_back(ctx0, out, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    out = ggml_rope_set_offset(out, n_embd_head_nope);
    cb(out, "attn_derope", il);

    out = ggml_reshape_3d(ctx0, out, o_group_dim, n_groups, nt);
    out = ggml_permute(ctx0, out, 0, 2, 1, 3);

    ggml_tensor * oa = ggml_mul_mat(ctx0, layer.wo_a, out);
    if (layer.wo_a_s) {
        // one scalar for all groups, so it commutes with the grouped matmul
        oa = ggml_mul(ctx0, oa, layer.wo_a_s);
    }
    cb(oa, "attn_wo_a", il);

    oa = ggml_permute(ctx0, oa, 0, 2, 1, 3);
    oa = ggml_cont_2d(ctx0, oa, o_lora_rank*n_groups, nt);

    out = build_lora_mm(layer.wo_b, oa, layer.wo_b_s);
    cb(out, "attn_out", il);

    return out;
}

// Score this layer's queries against the shared index keys and keep the best compressed positions.
// The keys were published by an earlier layer, so this only builds the query side.
ggml_tensor * llama_model_deepseek41::graph::build_indexer_top_k(
        const llama_model & model,
        llm_graph_input_dsv4 * inp_dsv4,
        const llm_graph_input_dsv4::comp_input & inp_comp,
        ggml_tensor * qr,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    const auto & layer = model.layers[il];

    const int64_t n_idx_head      = hparams.indexer_n_head;
    const int64_t n_idx_head_dim  = hparams.indexer_head_size;
    const int64_t n_idx_head_rope = hparams.n_rot();
    const int64_t n_idx_head_nope = n_idx_head_dim - n_idx_head_rope;
    const int64_t nt              = cur->ne[1];

    GGML_ASSERT(inp_comp.kq_mask);
    GGML_ASSERT(n_idx_head_dim >= n_idx_head_rope);

    ggml_tensor * idx_q = build_lora_mm(layer.indexer_attn_q_b, qr, layer.indexer_attn_q_b_s);
    idx_q = ggml_reshape_3d(ctx0, idx_q, n_idx_head_dim, n_idx_head, nt);
    idx_q = ggml_rope_ext(ctx0, idx_q, inp_pos, nullptr, n_idx_head_rope, rope_type, n_ctx_orig,
            hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
            dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
    idx_q = ggml_rope_set_offset(idx_q, n_idx_head_nope);
    cb(idx_q, "idx_q", il);

    ggml_tensor * idx_k_rot = inp_dsv4->get_lid().k_rot;
    if (idx_k_rot) {
        idx_q = llama_mul_mat_hadamard(ctx0, idx_q, idx_k_rot);
        cb(idx_q, "idx_q_rot", il);
    }

    // one weight per head, scaled so the score matches the reference's
    // softmax_scale * n_heads**-0.5
    ggml_tensor * idx_w = build_lora_mm(layer.indexer_proj, cur);
    idx_w = ggml_scale(ctx0, idx_w, 1.0f/sqrtf(float(n_idx_head_dim*n_idx_head)));
    cb(idx_w, "idx_weights", il);

    ggml_tensor * idx_k = inp_dsv4->mctx->get_lid()->get_k(ctx0, il);

    const int64_t n_comp = inp_comp.kq_mask->ne[0];
    GGML_ASSERT(n_comp > 0);
    GGML_ASSERT(n_comp <= idx_k->ne[2]);

    idx_k = ggml_view_4d(ctx0, idx_k,
            idx_k->ne[0], idx_k->ne[1], n_comp, idx_k->ne[3],
            idx_k->nb[1], idx_k->nb[2], idx_k->nb[3], 0);
    cb(idx_k, "idx_k", il);

    const int64_t n_stream = idx_k->ne[3];
    idx_q = ggml_view_4d(ctx0, idx_q,
            idx_q->ne[0], idx_q->ne[1], idx_q->ne[2]/n_stream, n_stream,
            idx_q->nb[1], idx_q->nb[2], idx_q->nb[3]/n_stream, 0);
    idx_w = ggml_view_4d(ctx0, idx_w,
            idx_w->ne[0], idx_w->ne[1]/n_stream, idx_w->ne[2], n_stream,
            idx_w->nb[1], idx_w->nb[2]/n_stream, idx_w->nb[3]/n_stream, 0);

    // score = sum_h w[t,h] * relu(q[t,h] . k[c]). The per-head product is [n_comp, nt, n_head] f32
    // before the head sum: 13 GiB at 200K ctx (100K compressed rows) x ubatch 512 x 64 heads, which
    // sched_reserve sized at load and Thor could not hold. Above LLAMA_DSV41_IDX_CHUNK_MIB (default
    // 1024) the query tokens go through in chunks, concatenated to the same [n_comp, nt] score.
    // Chunks are multiples of 32 rows and a short tail joins the last one: the CUDA backend switches to
    // another mat-mul kernel at <= 16 columns, which rounds differently (~2e-3) and changes top-k picks.
    ggml_tensor * idx_k_p = ggml_permute(ctx0, idx_k, 0, 2, 1, 3);
    // LLAMA_DSV41_IDX_FUSE (default on): put the heads in dim 0 of the product so the head sum needs
    // no [n_comp, nt, n_head] transposes. mul_mat(q [D, n_head*nt], k [D, n_comp]) -> [n_head*nt, n_comp],
    // relu, times w [n_head*nt] broadcast, sum over each n_head run -> [nt, n_comp], one small 2D
    // transpose. Same element ops and head-sum order; only the mat-mul orientation changes, so it is
    // not bit-exact (judged by the closeness rule). =0 keeps the swap02 path.
    static const bool idx_fuse = [] {
        const char * e = getenv("LLAMA_DSV41_IDX_FUSE");
        return !(e && e[0] == '0');
    }();
    // prefill only (>= 32 query rows): decode and spec-verify graphs keep the bit-exact path
    const bool fuse = idx_fuse && n_stream == 1 && idx_k->ne[1] == 1 && nt >= 32;
    ggml_tensor * idx_k_2d = nullptr;
    if (fuse) {
        idx_k_2d = ggml_view_2d(ctx0, idx_k, idx_k->ne[0], n_comp, idx_k->nb[2], 0);
        if (idx_k_2d->type != GGML_TYPE_F32) {
            idx_k_2d = ggml_cast(ctx0, idx_k_2d, GGML_TYPE_F32);                     // src1 of the mat-mul
        }
    }
    auto score_rows = [&](ggml_tensor * q, ggml_tensor * w) {
        if (fuse) {
            const int64_t n = q->ne[2];
            ggml_tensor * q2 = ggml_is_contiguous(q) ? q : ggml_cont(ctx0, q);
            q2 = ggml_reshape_2d(ctx0, q2, q->ne[0], q->ne[1]*n);                    // [D, n_head*n]
            ggml_tensor * w2 = ggml_is_contiguous(w) ? w : ggml_cont(ctx0, w);
            w2 = ggml_reshape_2d(ctx0, w2, w->ne[0]*w->ne[1], 1);                    // [n_head*n, 1]
            ggml_tensor * s = ggml_mul_mat(ctx0, q2, idx_k_2d);                       // [n_head*n, n_comp]
            s = ggml_relu(ctx0, s);
            s = ggml_mul(ctx0, s, w2);
            s = ggml_reshape_2d(ctx0, s, q->ne[1], n*n_comp);                         // [n_head, n*n_comp]
            s = ggml_sum_rows(ctx0, s);                                              // [1, n*n_comp]
            s = ggml_reshape_2d(ctx0, s, n, n_comp);
            return ggml_cont(ctx0, ggml_transpose(ctx0, s));                          // [n_comp, n]
        }
        ggml_tensor * s = ggml_mul_mat(ctx0, idx_k_p, ggml_permute(ctx0, q, 0, 2, 1, 3));
        s = dsv41_swap02(ctx0, s);
        s = ggml_relu(ctx0, s);
        s = ggml_mul(ctx0, s, w);
        s = ggml_sum_rows(ctx0, s);
        return dsv41_swap02(ctx0, s);
    };
    static const int64_t chunk_bytes = [] {
        const char * e = getenv("LLAMA_DSV41_IDX_CHUNK_MIB");
        const int64_t mib = e ? atoll(e) : 1024;
        return (mib > 0 ? mib : 1024) << 20;
    }();
    const int64_t nt_s      = idx_q->ne[2];
    const int64_t row_bytes = n_comp * n_idx_head * (int64_t) sizeof(float);
    const int64_t ct_min    = 32;
    const int64_t ct        = std::max(ct_min, chunk_bytes / row_bytes / ct_min * ct_min);

    ggml_tensor * score = nullptr;
    if (n_stream != 1 || ct >= nt_s) {
        score = score_rows(idx_q, idx_w);
    } else {
        for (int64_t t0 = 0, n = 0; t0 < nt_s; t0 += n) {
            n = nt_s - t0 < ct + ct_min ? nt_s - t0 : ct;
            ggml_tensor * q = ggml_view_4d(ctx0, idx_q, idx_q->ne[0], idx_q->ne[1], n, 1,
                    idx_q->nb[1], idx_q->nb[2], idx_q->nb[3], t0*idx_q->nb[2]);
            ggml_tensor * w = ggml_view_4d(ctx0, idx_w, idx_w->ne[0], n, idx_w->ne[2], 1,
                    idx_w->nb[1], idx_w->nb[2], idx_w->nb[3], t0*idx_w->nb[1]);
            ggml_tensor * s = score_rows(q, w);
            score = score ? ggml_concat(ctx0, score, s, 1) : s;
        }
    }

    // the attention mask is F16 when flash attention is on, and this score is F32. the mask only
    // ever holds 0 or -inf, so widening it is exact.
    ggml_tensor * mask = inp_comp.kq_mask;
    if (mask->type != score->type) {
        mask = ggml_cast(ctx0, mask, score->type);
    }

    score = ggml_add(ctx0, score, mask);
    cb(score, "idx_score", il);

    // Two-level top-k (model.py Indexer.forward): the candidate source picks blocks from its own
    // score but does not restrict itself; every later index source scores only inside them.
    // published_candidates stays null while every block is kept, which is then a no-op.
    if (hparams.dsv41_has_candidates()) {
        const int32_t cs = hparams.dsv41_candidate_source;
        if (il == cs) {
            published_candidates = dsv41_build_candidate_blocks(ctx0, score, mask,
                    hparams.dsv41_candidate_topk_blocks, hparams.dsv41_candidate_block_size);
            if (published_candidates) {
                cb(published_candidates, "idx_cand_blocks", il);
            }
        } else if (il > cs && published_candidates) {
            score = dsv41_apply_candidate_blocks(ctx0, score, published_candidates,
                    hparams.dsv41_candidate_block_size);
            cb(score, "idx_score_cand", il);
        }
    }

    const uint32_t n_top_k = score->ne[0] < hparams.indexer_top_k ? score->ne[0] : hparams.indexer_top_k;

    ggml_tensor * top_k = ggml_cont(ctx0, ggml_top_k(ctx0, score, n_top_k));
    cb(top_k, "idx_top_k", il);

    return top_k;
}

// DeepSeek-V4.1 attention: a sliding window of raw KV, plus, where the layer uses one, the
// compressed positions the indexer picked, concatenated into a single masked attention.
//
// Only a source layer compresses. The layers after it read the same rows, which the KV cache
// hands them through the reuse callback, so a reader builds no compressor at all.
ggml_tensor * llama_model_deepseek41::graph::build_attention_v41(
        const llama_model & model,
        llm_graph_input_dsv4 * inp_dsv4,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) const {
    const auto & layer = model.layers[il];
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();

    const int64_t n_embd_head      = hparams.n_embd_head_k();
    const int64_t n_embd_head_rope = hparams.n_rot();
    const int64_t nt               = cur->ne[1];
    const int64_t ratio            = hparams.dsv4_compress_ratios[il];

    GGML_ASSERT(n_embd_head == n_embd_head_v);
    GGML_ASSERT(n_head % hparams.dsv4_o_group_count == 0);

    const dsv41_rope_cfg rc = rope_cfg(il);

    // Query. V4 normalizes again after wq_b; V4.1 normalizes only the low rank part.
    ggml_tensor * qr = build_lora_mm(layer.wq_a, cur, layer.wq_a_s);
    qr = build_norm(qr, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "qr", il);

    ggml_tensor * q = build_lora_mm(layer.wq_b, qr, layer.wq_b_s);
    q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, nt);
    q = ggml_rope_ext(ctx0, q, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    q = ggml_rope_set_offset(q, n_embd_head - n_embd_head_rope);
    cb(q, "q", il);

    // the sliding window KV, which every layer keeps for itself
    ggml_tensor * kv = build_lora_mm(layer.wkv, cur, layer.wkv_s);
    kv = build_norm(kv, layer.attn_kv_norm, nullptr, LLM_NORM_RMS, il);
    kv = ggml_reshape_3d(ctx0, kv, n_embd_head, 1, nt);
    kv = ggml_rope_ext(ctx0, kv, inp_pos, nullptr, n_embd_head_rope, rope_type, rc.n_ctx_orig,
            rc.base, rc.scale, rc.ext_factor, rc.attn_factor, rc.beta_fast, rc.beta_slow);
    kv = ggml_rope_set_offset(kv, n_embd_head - n_embd_head_rope);
    cb(kv, "kv", il);

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    ggml_tensor * out = nullptr;

    if (ratio == 0) {
        // no compressed stream, so this layer sees only its own window
        out = build_raw_attention(inp_attn, q, kv, layer.attn_sinks, kq_scale, il);

        return build_attention_tail(model, out, inp_pos, nt, il);
    }

    // The plan slot follows the ratio, since a plan encodes how many tokens make a row. The rows
    // themselves always live in the CSA cache, and the index keys in the indexer cache, whichever
    // plan produced them.
    const bool use_csa = (uint32_t) ratio == inp_dsv4->mctx->get_csa_state()->get_ratio();

    const auto & inp_comp = use_csa ? inp_dsv4->get_csa() : inp_dsv4->get_hca();

    const llama_dsv4_comp_state * comp_state = use_csa
        ? inp_dsv4->mctx->get_csa_state()
        : inp_dsv4->mctx->get_hca_state();

    GGML_ASSERT(inp_comp.kq_mask && "a compressed layer needs a plan for its ratio");

    if (hparams.dsv41_is_kv_source(il) && inp_comp.state_pos) {
        ggml_tensor * state_kv = build_lora_mm(layer.attn_comp_wkv, cur);
        cb(state_kv, "comp_state_kv", il);

        // At ratio 1 there is nothing to pool and the file carries no gate. The softmax below
        // then runs over a single element and returns 1.0 whatever the score holds, so the
        // values reach the cache unweighted, which is what a plain projection means.
        ggml_tensor * state_score = layer.attn_comp_wgate
            ? build_lora_mm(layer.attn_comp_wgate, cur)
            : state_kv;
        cb(state_score, "comp_state_score", il);

        const dsv4_state_tensors restored = dsv4_build_state_restore(ctx0, inp_comp, comp_state, il);

        ggml_tensor * base_kv = dsv4_view_2d(
                ctx0, restored.kv, restored.kv->ne[0], comp_state->get_n_rows(), 0);
        ggml_tensor * base_score = dsv4_view_2d(
                ctx0, restored.score, restored.score->ne[0], comp_state->get_n_rows(), 0);

        ggml_tensor * source_kv    = ggml_concat(ctx0, base_kv,    state_kv,    1);
        ggml_tensor * source_score = ggml_concat(ctx0, base_score, state_score, 1);

        // the indexer reads the latent before it is rotated, so ask for both forms at once
        ggml_tensor * latent_pre = nullptr;

        ggml_tensor * latent = build_hca_compressed_kv_from_state(
                source_kv,
                source_score,
                inp_comp.state_read_idxs,
                inp_comp.state_write_pos,
                layer.attn_comp_norm,
                ratio,
                n_embd_head,
                "comp_kv",
                il,
                &latent_pre);

        if (hparams.dsv41_owns_index_k(il)) {
            const int64_t n_idx_head_dim  = hparams.indexer_head_size;
            const int64_t n_idx_head_rope = hparams.n_rot();

            ggml_tensor * idx_k = build_lora_mm(layer.indexer_attn_k, latent_pre);
            idx_k = build_norm(idx_k, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
            idx_k = ggml_rope_ext(ctx0, idx_k, inp_comp.state_write_pos, nullptr, n_idx_head_rope,
                    rope_type, n_ctx_orig, hparams.dsv4_compress_rope_base, freq_scale, ext_factor,
                    dsv4_rope_attn_factor(freq_scale, ext_factor), beta_fast, beta_slow);
            idx_k = ggml_rope_set_offset(idx_k, n_idx_head_dim - n_idx_head_rope);
            cb(idx_k, "idx_k_new", il);

            if (inp_dsv4->get_lid().k_rot) {
                idx_k = llama_mul_mat_hadamard(ctx0, idx_k, inp_dsv4->get_lid().k_rot);
            }

            ggml_build_forward_expand(gf, inp_dsv4->mctx->get_lid()->cpy_k(
                        ctx0, idx_k, inp_comp.state_write_idxs, il));
        }

        if (inp_dsv4->get_csa().k_rot) {
            latent = llama_mul_mat_hadamard(ctx0, latent, inp_dsv4->get_csa().k_rot);
            cb(latent, "comp_kv_rot", il);
        }

        ggml_build_forward_expand(gf, inp_dsv4->mctx->get_csa()->cpy_k(
                    ctx0, latent, inp_comp.state_write_idxs, il));

        // carry whatever did not complete a row into the next ubatch
        ggml_tensor * snapshot_kv    = ggml_concat(ctx0, restored.kv,    state_kv,    1);
        ggml_tensor * snapshot_score = ggml_concat(ctx0, restored.score, state_score, 1);

        const dsv4_state_tensors snapshot = dsv4_build_state_snapshot(
                ctx0, inp_comp, comp_state, snapshot_kv, snapshot_score, il);
        if (snapshot.kv != nullptr) {
            ggml_build_forward_expand(gf, snapshot.kv);
        }
        if (snapshot.score != nullptr) {
            ggml_build_forward_expand(gf, snapshot.score);
        }

        ggml_tensor * persist_kv = ggml_get_rows(ctx0, state_kv, inp_comp.state_persist_src_idxs);
        ggml_tensor * persist_score = ggml_get_rows(ctx0, state_score, inp_comp.state_persist_src_idxs);

        ggml_build_forward_expand(gf, comp_state->cpy_kv(
                    ctx0, persist_kv, inp_comp.state_persist_dst_idxs, il));
        ggml_build_forward_expand(gf, comp_state->cpy_score(
                    ctx0, persist_score, inp_comp.state_persist_dst_idxs, il));
    }

    // an index source picks the positions; the layers in between reuse what it picked. The
    // picks index the compressed rows of the shared stream, so they only carry over between
    // layers at the same ratio, where the row count is the same.
    ggml_tensor * top_k = nullptr;
    if (hparams.dsv41_is_index_source(il)) {
        top_k = build_indexer_top_k(model, inp_dsv4, inp_comp, qr, cur, inp_pos, il);
        published_top_k[il] = top_k;
    } else if (const int32_t src = hparams.dsv41_topk_source[il];
               src >= 0 && hparams.dsv4_compress_ratios[src] == (uint32_t) ratio && published_top_k[src]) {
        top_k = published_top_k[src];
        cb(top_k, "idx_top_k_reused", il);
    }

    ggml_tensor * k_rot = inp_attn->self_k_rot;
    if (k_rot) {
        q  = llama_mul_mat_hadamard(ctx0, q, k_rot);
        kv = llama_mul_mat_hadamard(ctx0, kv, k_rot);
    }

    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, kv);

    const llama_kv_cache_dsv4_raw_context * mctx_raw = inp_attn->mctx;

    ggml_build_forward_expand(gf, mctx_raw->cpy_k(ctx0, kv, inp_attn->get_k_idxs(), il));

    ggml_tensor * raw_k = mctx_raw->get_k(ctx0, il);
    cb(raw_k, "raw_k", il);

    ggml_tensor * comp_k = inp_dsv4->mctx->get_csa()->get_k(ctx0, il);

    const int64_t n_comp = inp_comp.kq_mask->ne[0];
    GGML_ASSERT(n_comp > 0);
    GGML_ASSERT(n_comp <= comp_k->ne[2]);

    comp_k = ggml_view_4d(ctx0, comp_k,
            comp_k->ne[0], comp_k->ne[1], n_comp, comp_k->ne[3],
            comp_k->nb[1], comp_k->nb[2], comp_k->nb[3], 0);
    cb(comp_k, "comp_k", il);

    ggml_tensor * k_all = ggml_concat(ctx0, raw_k, comp_k, 2);
    cb(k_all, "k_all", il);

    ggml_tensor * raw_mask  = inp_attn->get_kq_mask();
    ggml_tensor * comp_mask = top_k
        ? build_top_k_mask(inp_comp.kq_mask, top_k, "comp_top_k_mask", il)
        : inp_comp.kq_mask;

    ggml_tensor * kq_mask = ggml_concat(ctx0, raw_mask, comp_mask, 0);
    cb(kq_mask, "kq_mask", il);

    const int64_t n_kv_max = top_k
        ? std::min<int64_t>(raw_mask->ne[0], hparams.n_swa) + top_k->ne[0]
        : 0;

    out = build_attn_mha(q, k_all, k_all, nullptr, kq_mask, layer.attn_sinks,
            nullptr, n_kv_max, kq_scale, il);
    if (k_rot) {
        out = llama_mul_mat_hadamard(ctx0, out, k_rot);
    }
    cb(out, "attn_out_raw", il);

    return build_attention_tail(model, out, inp_pos, nt, il);
}

// Tiered tail experts: per tiered layer the router mask, the id -> slot map and the unmasked top-k (requests).
// set_input lands the previous plan's reads and writes mask/slot map; post_compute plans the next reads.
class llm_graph_input_tiered : public llm_graph_input_i {
public:
    struct ent {
        int li = -1;
        ggml_tensor * mask     = nullptr;   // F32 [n_expert]: 0 or -INF, added to the selection bias
        ggml_tensor * slot_map = nullptr;   // F32 [1, n_expert]
        ggml_tensor * req      = nullptr;   // I32 [n_expert_used, n_tokens], graph output
    };

    llm_graph_input_tiered(deepseek41_tiered * rt, const llama_cparams * cp, int64_t n_tokens) : rt(rt), cp(cp), n_tokens(n_tokens) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        rt->verify_resident_once();
        rt->commit();
        hm.resize(rt->n_expert);
        hs.resize(rt->n_expert);
        for (const auto & e : ents) {
            if (!e.mask) {
                continue;   // LLAMA_TIERED_MISS=fetch: no mask, the slot map is computed in the graph
            }
            rt->fill_inputs(e.li, hm.data(), hs.data());
            ggml_backend_tensor_set(e.mask, hm.data(), 0, ggml_nbytes(e.mask));
            if (e.slot_map) {
                ggml_backend_tensor_set(e.slot_map, hs.data(), 0, ggml_nbytes(e.slot_map));
            }
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        return params.ubatch.n_tokens == n_tokens;
    }

    bool needs_post_compute() const override { return (rt->k > 0 && !ents.empty()) || !dump.empty(); }

    void post_compute(const llama_ubatch * ubatch) override {
        if (!dump.empty() && !cp->warmup) {
            const int fwd = rt->dump_take();
            if (fwd >= 0) {
                for (const auto & d : dump) {
                    rt->dump_tensor(fwd, d.il, d.pool, d.name, d.t);
                }
                for (const auto & m : dump_meta) {
                    const int64_t ne[4] = {4, 1, 1, 1};
                    rt->dump_raw(fwd, m[0], m[1], 1, ne, "pool_meta", &m[2], 4 * sizeof(int32_t));
                }
                fflush(rt->dump_f);
            }
        }
        if (rt->k <= 0 || ents.empty()) {
            return;
        }
        if (rt->miss_fetch) {
            rt->end_forward_fetch(ubatch ? (int) ubatch->n_tokens : (int) n_tokens);
            return;   // residency already updated inside the graph
        }
        if (cp->warmup) {
            return;   // a warmup decode must not change residency
        }
        for (const auto & e : ents) {
            if (!e.req) {
                continue;
            }
            GGML_ASSERT(ggml_is_contiguous(e.req));
            hreq.resize(ggml_nelements(e.req));
            ggml_backend_tensor_get(e.req, hreq.data(), 0, ggml_nbytes(e.req));
            rt->plan(e.li, hreq.data(), (int) e.req->ne[1], (int) e.req->ne[0]);
        }
    }

    deepseek41_tiered * rt;
    const llama_cparams * cp;
    const int64_t n_tokens;
    std::vector<ent> ents;

    // LLAMA_TIERED_DUMP: graph outputs read back after the compute; pool_meta = {il, pool, lo, hi, slot_map, in_map}
    struct dent {
        int il, pool;
        std::string name;
        ggml_tensor * t;
    };
    std::vector<dent> dump;
    std::vector<std::array<int32_t, 6>> dump_meta;

private:
    std::vector<float>   hm, hs;
    std::vector<int32_t> hreq;
};

llama_model_deepseek41::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llama_model_deepseek4::graph(params) {
    const auto & pmodel = static_cast<const llama_model_deepseek41 &>(model);

    ggml_tensor * cur;

    ggml_tensor * inp = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    llm_graph_input_dsv4 * inp_dsv4 = build_inp_dsv4();
    llm_graph_input_dsv4_raw * inp_attn = inp_dsv4->get_raw();
    ggml_build_forward_expand(gf, inp_attn->self_kq_mask);

    // tiered tail experts (k == 72 is the fixed full cache: the plain pool graph, no inputs)
    llm_graph_input_tiered * inp_tiered = nullptr;
    if (pmodel.tiered && !pmodel.tiered->fixed) {
        inp_tiered = static_cast<llm_graph_input_tiered *>(res->add_input(
                std::make_unique<llm_graph_input_tiered>(pmodel.tiered.get(), &cparams, n_tokens)));
    }

    const int64_t hc = hparams.dsv4_hc_mult;
    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    // Layer 0 has no previous sublayer to take a mix from, so the reference hands it a one-hot
    // that selects the first copy.
    ggml_tensor * pre_mix = ggml_concat(ctx0,
            ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1,      n_tokens), 1.0f),
            ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc - 1, n_tokens), 0.0f), 0);
    cb(pre_mix, "hc_pre_init", -1);

    if (inp_tiered && (pmodel.tiered->dump_f || pmodel.tiered->keep_mask) && !pmodel.tiered->dump_est_printed) {
        // LLAMA_TIERED_DUMP: compute-buffer bytes the marked outputs keep alive, per dumped layer, for a 3-token ubatch
        pmodel.tiered->dump_est_printed = true;
        const int64_t T = 3, E = hparams.n_embd, U = hparams.n_expert_used();
        const int il_hi = (int) std::min<int64_t>(pmodel.tiered->dump_hi, n_layer - 1);
        for (int il = pmodel.tiered->dump_lo; il <= il_hi; ++il) {
            const int ti = pmodel.tiered->find(il);
            if (ti < 0 || (size_t) il >= pmodel.expert_pools.size()) {
                continue;
            }
            const auto & tl = pmodel.tiered->layers[ti];
            int64_t n_pool = (int64_t) pmodel.expert_pools[il].size();
            if (pmodel.tiered->miss_fetch && U * T > tl.k && std::min<int64_t>(U * T, tl.n_tail) > tl.k) {
                ++n_pool;   // overflow pool
            }
            // ffn_in + moe_out [E, T]; topk + weights [U, T]; maps [n_expert, 4]; pool_sum [E, U, T];
            // per pool: ids [U, T], down + weighted [E, U, T]
            const int64_t n = 2 * E * T + 2 * U * T + 4 * (int64_t) hparams.n_expert + E * U * T + n_pool * (U * T + 2 * E * U * T);
            LLAMA_LOG_INFO("%s: LLAMA_TIERED_DUMP: layer %d (%" PRId64 " pools): about %.2f MiB more compute buffer at 3 tokens "
                           "(upper bound, the marked tensors are not reused)\n", __func__, il, n_pool, 4.0 * (double) n / 1048576.0);
        }
    }

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = dsv41_hc_mean(ctx0, inpL);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        // the engram sits before the block and writes straight into the stream. An image arrives
        // as an embd ubatch, and the reference zeroes the gate on image positions, so the block
        // is skipped outright. Text after the image stops its look-back there on its own: those
        // cells carry LLAMA_TOKEN_NULL, the reference's DEAD.
        if (pmodel.engram_index(il) >= 0 && ubatch.embd == nullptr) {
            inpL = build_engram(model, inpL, build_inp_engram(model, il), il);
            cb(inpL, "engram_out", il);
        }

        ggml_tensor * residual = inpL;
        ggml_tensor * attn_pre = nullptr;
        ggml_tensor * post     = nullptr;
        ggml_tensor * comb     = nullptr;

        // this sublayer's mixes are for the next one, so the collapse uses the incoming mix
        build_hc_mixes(inpL,
                model.layers[il].hc_attn_fn,
                model.layers[il].hc_attn_scale,
                model.layers[il].hc_attn_base,
                &attn_pre, &post, &comb, il);

        cur = build_hc_pre(inpL, pre_mix, il);
        cb(cur, "hc_attn_pre", il);

        cur = build_norm(cur, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention_v41(model, inp_dsv4, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        cb(inpL, "hc_attn_post", il);

        residual = inpL;

        // the FFN mix is what the next layer's attention collapses with
        build_hc_mixes(inpL,
                model.layers[il].hc_ffn_fn,
                model.layers[il].hc_ffn_scale,
                model.layers[il].hc_ffn_base,
                &pre_mix, &post, &comb, il);

        cur = build_hc_pre(inpL, attn_pre, il);
        cb(cur, "hc_ffn_pre", il);

        ggml_build_forward_expand(gf, residual);
        ggml_build_forward_expand(gf, post);
        ggml_build_forward_expand(gf, comb);

        cur = build_norm(cur, model.layers[il].ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        const auto & layer = model.layers[il];
        ggml_tensor * exp_probs_b = layer.ffn_exp_probs_b;

        // may apply exp_probs_b_vl if the input is from mtmd
        if (ubatch.embd != nullptr && layer.ffn_exp_probs_b_vl) {
            exp_probs_b = layer.ffn_exp_probs_b_vl;
        }

        const std::vector<llm_moe_pool> * moe_pools =
            (size_t) il < pmodel.expert_pools.size() && !pmodel.expert_pools[il].empty() ? &pmodel.expert_pools[il] : nullptr;

        // Tiered layer: mask absent tail experts through the selection bias, read the unmasked top-k as requests,
        // and map tail ids to cache slots. The router matmul runs once and goes in through probs_in.
        ggml_tensor * router_logits = nullptr;
        std::vector<llm_moe_pool> pools_t;
        const int ti = inp_tiered ? pmodel.tiered->find(il) : -1;
        ggml_tensor * selected_in = nullptr;
        if (ti >= 0 && pmodel.tiered->miss_fetch) {
            // LLAMA_TIERED_MISS=fetch: the router is the resident model's (no mask). Its top-k goes to a CPU custom
            // op that reads every missing selected expert into the cache before the experts below run; build_moe_ffn
            // takes the same top-k through selected_experts_in, so the slot map covers exactly what it computes.
            GGML_ASSERT(hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS && hparams.n_expert_groups <= 1);
            const auto & tly = pmodel.tiered->layers[ti];
            GGML_ASSERT(tly.k > 0);
            llm_graph_input_tiered::ent e;
            e.li = ti;

            router_logits = build_lora_mm(layer.ffn_gate_inp, cur);
            ggml_prec_set_acc(router_logits, GGML_PREC_F32);
            cb(router_logits, "ffn_moe_logits", il);

            ggml_tensor * probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, router_logits));
            selected_in = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, ggml_add(ctx0, probs, exp_probs_b), hparams.n_expert_used()));
            cb(selected_in, "ffn_moe_tiered_sel", il);

            ggml_tensor * args[1] = { selected_in };
            ggml_tensor * maps = ggml_custom_4d(ctx0, GGML_TYPE_F32, 1, n_expert, 4, 1, args, 1,
                                                deepseek41_tiered::fetch_op, 1,
                                                (void *) &pmodel.tiered->layers[ti]);
            cb(maps, "ffn_moe_tiered_fetch", il);
            auto plane = [&](int p) {
                return ggml_view_2d(ctx0, maps, 1, n_expert, maps->nb[1], (size_t) p * maps->nb[2]);
            };

            pools_t = *moe_pools;
            const int ip = tly.pool;
            pools_t[ip].slot_map = plane(0);
            // more pairs than cache slots: rows beyond k go to the shared overflow cache, a second pool over the
            // same id range; membership then comes from the maps instead of lo/hi
            const int64_t n_pairs = (int64_t) hparams.n_expert_used() * n_tokens;
            if (n_pairs > tly.k && std::min<int64_t>(n_pairs, tly.n_tail) > tly.k) {
                const int64_t worst = std::min<int64_t>(n_pairs, tly.n_tail) - tly.k;
                if (worst > pmodel.tiered->n_ovf) {
                    throw std::runtime_error(format("tiered: layer %d may need %" PRId64 " overflow slots for %" PRId64
                                                    " tokens, have %d; lower n_ubatch or raise LLAMA_TIERED_OVERFLOW",
                                                    il, worst, (int64_t) n_tokens, pmodel.tiered->n_ovf));
                }
                pools_t[ip].in_map = plane(1);
                llm_moe_pool ov = pools_t[ip];
                ov.gate     = tly.ovf[0];
                ov.up       = tly.ovf[1];
                ov.down     = tly.ovf[2];
                ov.slot_map = plane(2);
                ov.in_map   = plane(3);
                pools_t.insert(pools_t.begin() + ip + 1, ov);
            }
            moe_pools = &pools_t;
            inp_tiered->ents.push_back(e);
        } else if (ti >= 0) {
            GGML_ASSERT(hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS && hparams.n_expert_groups <= 1);
            llm_graph_input_tiered::ent e;
            e.li = ti;
            e.mask = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_expert);
            ggml_set_input(e.mask);
            cb(e.mask, "ffn_moe_tiered_mask", il);

            router_logits = build_lora_mm(layer.ffn_gate_inp, cur);
            ggml_prec_set_acc(router_logits, GGML_PREC_F32);
            cb(router_logits, "ffn_moe_logits", il);

            if (pmodel.tiered->layers[ti].k > 0) {
                ggml_tensor * probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, router_logits));
                // top-k is a strided view of the argsort: make it contiguous so it can be read back whole
                e.req = ggml_cont(ctx0, ggml_argsort_top_k(ctx0, ggml_add(ctx0, probs, exp_probs_b), hparams.n_expert_used()));
                ggml_set_output(e.req);
                cb(e.req, "ffn_moe_tiered_req", il);
                ggml_build_forward_expand(gf, e.req);

                e.slot_map = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, n_expert);
                ggml_set_input(e.slot_map);
                cb(e.slot_map, "ffn_moe_tiered_slot_map", il);
                pools_t = *moe_pools;
                pools_t[pmodel.tiered->layers[ti].pool].slot_map = e.slot_map;
                moe_pools = &pools_t;
            }
            exp_probs_b = ggml_add(ctx0, exp_probs_b, e.mask);
            cb(exp_probs_b, "ffn_moe_tiered_bias", il);
            inp_tiered->ents.push_back(e);
        }

        ggml_tensor * ffn_in = cur;
        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                exp_probs_b,
                n_expert, hparams.n_expert_used(),
                LLM_FFN_SILU, hparams.expert_weights_norm,
                hparams.expert_weights_scale,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                /* probs_in */ router_logits, /* gate_up_exps */ nullptr,
                /* up_exps_s */ nullptr, /* gate_exps_s */ nullptr, /* down_exps_s */ nullptr,
                /* selected_experts_in */ selected_in,
                moe_pools);
        cb(moe_out, "ffn_moe_out", il);

        if (ti >= 0 && pmodel.tiered->dump_layer(il, n_tokens)) {
            // LLAMA_TIERED_DUMP: mark this layer's MoE tensors as outputs; post_compute reads them back
            auto & dl = inp_tiered->dump;
            const bool to_file = pmodel.tiered->dump_f != nullptr;
            // LLAMA_TIERED_DUMP marks every kind and records it; LLAMA_TIERED_KEEP alone only marks its kinds
            auto add = [&](ggml_tensor * t, int pool, const char * nm) {
                if (!to_file && !(pmodel.tiered->keep_mask >> deepseek41_tiered::dump_kind(nm) & 1u)) {
                    return;
                }
                ggml_set_output(t);
                if (to_file) {
                    dl.push_back({il, pool, nm, t});
                }
            };
            add(ffn_in, -1, "ffn_in");
            add(moe_out, -1, "moe_out");
            const std::string sfx = "-" + std::to_string(il);
            const int n_pool = moe_pools ? (int) moe_pools->size() : 0;
            auto pool_of = [&](const ggml_tensor * w) {
                for (int ip = 0; ip < n_pool; ++ip) {
                    if ((*moe_pools)[ip].down == w) {
                        return ip;
                    }
                }
                return -1;
            };
            for (int ip = 0; to_file && ip < n_pool; ++ip) {
                const auto & pl = (*moe_pools)[ip];
                inp_tiered->dump_meta.push_back({(int32_t) il, ip, pl.lo, pl.hi, pl.slot_map ? 1 : 0, pl.in_map ? 1 : 0});
            }
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                ggml_tensor * t = ggml_graph_node(gf, i);
                const std::string nm = ggml_get_name(t);
                if (nm == "ffn_moe_topk" + sfx) {
                    add(t, -1, "topk");
                } else if (nm == "ffn_moe_weights" + sfx) {
                    add(t, -1, "weights");
                } else if (nm == "ffn_moe_tiered_fetch" + sfx) {
                    add(t, -1, "maps");
                } else if (nm == "ffn_moe_pool_sum" + sfx) {
                    add(t, -1, "pool_sum");
                } else if (nm == "ffn_moe_down" + sfx && t->op == GGML_OP_MUL_MAT_ID) {
                    const int ip = pool_of(t->src[0]);
                    add(t->src[2], ip, "pool_ids");
                    add(t, ip, "pool_down");
                } else if (nm == "ffn_moe_weighted" + sfx && t->src[0] && t->src[0]->op == GGML_OP_MUL_MAT_ID) {
                    add(t, pool_of(t->src[0]->src[0]), "pool_weighted");
                }
            }
        }

        // REAP heal gain: scales the routed weighted sum only, never the shared expert. The
        // reference sums y = sum_k w_k * expert_k(x) + shared(x), and every routed expert ends in
        // its w2, so this equals the gain folded into the routed down-projections (NVFP4/Thor).
        if (hparams.reap_has_routed_gain && hparams.reap_routed_gain[il] != 1.0f) {
            moe_out = ggml_scale(ctx0, moe_out, hparams.reap_routed_gain[il]);
            cb(moe_out, "ffn_moe_out_healed", il);
        }

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, nullptr, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, post, comb, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_last", il);
    }

    if ((size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer]) {
        res->t_layer_inp[n_layer] = dsv41_hc_mean(ctx0, inpL);
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
    }

    if (inp_out_ids) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd*hc, n_tokens);
        inpL = ggml_reshape_3d(ctx0, ggml_get_rows(ctx0, flat, inp_out_ids), n_embd, hc, n_outputs);
        pre_mix = ggml_get_rows(ctx0, pre_mix, inp_out_ids);
    }

    // The last layer's FFN mix is the one nothing has consumed, and it collapses the copies here.
    // This is what a learned hyper-connection head does in V4, which is why this model has none.
    cur = build_hc_pre(inpL, pre_mix, -1);
    cb(cur, "hc_out", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = ggml_mul_mat(ctx0, model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
