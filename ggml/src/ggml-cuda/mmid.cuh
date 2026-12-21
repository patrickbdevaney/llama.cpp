#pragma once

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * ids, int32_t * ids_src1, int32_t * ids_dst, int32_t * expert_bounds,
        int n_experts, int n_tokens, int n_expert_used, int nchannels_y, int si1, int sis1, bool write_inverse, cudaStream_t stream);
void ggml_cuda_mmid_fill_i32(int32_t * p, int64_t n, int32_t v, cudaStream_t stream);
void ggml_cuda_mmid_zero_skipped(const int32_t * ids, int64_t si1, int n_expert_used, int n_tokens,
        float * dst, int64_t ne0, int64_t s1, int64_t s2, cudaStream_t stream);
