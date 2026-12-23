#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include "PhiloxRng.h"
#include "helpers.h"

namespace mespdec {

// Maximum supported draft tokens per step for constant-memory parameter packs
static constexpr int32_t kMaxSpeculativeDraftLen = 15;

// Unified sampling configuration for greedy and stochastic GPU decoding.
// When IsGreedy() is true, callers keep the legacy ArgMax fast path bit-exact.
// Filtering order (when stochastic): 1) top_k (if > 0), 2) top_p (if < 1.0f), then renormalize.
struct SamplingParams {
    float temperature = 0.0f; // <= 0.0f selects greedy ArgMax
    float top_p = 1.0f;       // Reserved for Phase 2 nucleus truncation; validated in CLI
    int32_t top_k = 0;        // 1 selects greedy ArgMax; >1 reserved for Phase 2
    uint64_t seed = 42;       // Deterministic Philox4x32 RNG seed

    bool IsGreedy() const noexcept {
        return temperature <= 0.0f || top_k == 1;
    }

    static SamplingParams Greedy(uint64_t seed = 42ULL) noexcept {
        return SamplingParams{0.0f, 1.0f, 1, seed};
    }
};

// Small parameter pack passed by value to the GPU input-preparation kernel.
// Resides in the GPU constant parameter bank, eliminating 5 separate H2D memcpy + stream syncs.
struct ForwardInputPack {
    int32_t tokens[kMaxSpeculativeDraftLen + 1];
    int32_t num_tokens = 0;
    int32_t past_kv_len = 0;
    int32_t num_logits_to_gather = 1;
    int32_t total_seq_len = 0;
    int32_t ctx_len = 0;
};

// Compact verification result written directly to mapped ZeroCopy host memory
struct SpeculativeVerifyResult {
    int32_t accepted_tokens[kMaxSpeculativeDraftLen + 1]; // Accepted draft tokens + bonus token
    int32_t target_choices[kMaxSpeculativeDraftLen + 1];  // Greedy Target ArgMax per row [0..K]
    int32_t n_accepted = 0;                               // Number of accepted draft tokens [0..K]
    int32_t next_bonus_token = 0;                         // Mismatched Target token or (K+1)-th bonus token
};

// Populates d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length,
// and d_context_lengths in a single GPU kernel launch with zero H2D memcpy syncs.
cuda::CudaError PrepareForwardTensors(const ForwardInputPack& pack,
                                      int32_t* d_input_ids,
                                      int32_t* d_position_ids,
                                      int32_t* d_last_token_ids,
                                      int32_t* d_sequence_length,
                                      int32_t* d_context_lengths,
                                      cudaStream_t stream);

// Populates 1-token Draft input tensors directly from a device token pointer
// produced by the previous step's ArgMaxSingleRow (enables zero-sync Draft chaining).
cuda::CudaError PrepareDraftForwardFromDevice(const int32_t* d_token_ptr,
                                              int32_t past_kv_len,
                                              int32_t total_seq_len,
                                              int32_t ctx_len,
                                              int32_t* d_input_ids,
                                              int32_t* d_position_ids,
                                              int32_t* d_last_token_ids,
                                              int32_t* d_sequence_length,
                                              int32_t* d_context_lengths,
                                              cudaStream_t stream);

// Populates (cur_k + 1)-token Target verification input tensors directly from
// bonus_token and device/ZeroCopy d_draft_proposals[0 .. cur_k - 1] (zero host sync).
cuda::CudaError PrepareTargetVerificationFromDevice(int32_t bonus_token,
                                                    const int32_t* d_draft_proposals,
                                                    int32_t cur_k,
                                                    int32_t past_kv_len,
                                                    int32_t total_seq_len,
                                                    int32_t ctx_len,
                                                    int32_t* d_input_ids,
                                                    int32_t* d_position_ids,
                                                    int32_t* d_last_token_ids,
                                                    int32_t* d_sequence_length,
                                                    int32_t* d_context_lengths,
                                                    cudaStream_t stream);

// Performs parallel warp/block ArgMax over a single logit row [0 .. vocab_size - 1]
// (masking padded columns >= vocab_size) and writes the winning token ID to out_token_ptr.
cuda::CudaError ArgMaxSingleRow(const float* d_logits_row,
                                int32_t vocab_size,
                                int32_t* out_token_ptr,
                                cudaStream_t stream);

// Phase 1 stochastic sampler: applies temperature scaling + softmax over active vocab
// [0 .. vocab_size - 1] (ignoring padded columns) and samples 1 token using stateless
// Philox4x32-10 + warp-scan CDF. If out_probs is non-null, writes normalized probabilities.
cuda::CudaError SampleTokenFromLogits(const float* d_logits_row,
                                      int32_t vocab_size,
                                      float temperature,
                                      uint64_t seed,
                                      uint64_t step_counter,
                                      int32_t row_idx,
                                      int32_t* out_token_ptr,
                                      float* out_probs,
                                      cudaStream_t stream);

// Phase 2 stochastic sampler: applies temperature scaling, optional top_k and sort-free
// top_p (nucleus) filtering, renormalization over active vocab [0 .. vocab_size - 1],
// and Philox4x32-10 inverse-CDF sampling. If out_probs is non-null, writes filtered probs.
cuda::CudaError SampleTokenWithParams(const float* d_logits_row,
                                      int32_t vocab_size,
                                      const SamplingParams& params,
                                      uint64_t step_counter,
                                      int32_t row_idx,
                                      int32_t* out_token_ptr,
                                      float* out_probs,
                                      cudaStream_t stream);

// Fused kernel: performs ArgMaxSingleRow for Draft step d AND simultaneously populates
// the 5 device input tensors for Draft step d + 1 in a single kernel launch.
cuda::CudaError ArgMaxAndPrepareDraft(const float* d_logits_row,
                                      int32_t vocab_size,
                                      int32_t* out_token_ptr,
                                      int32_t next_past_kv_len,
                                      int32_t next_total_seq_len,
                                      int32_t next_ctx_len,
                                      int32_t* d_next_input_ids,
                                      int32_t* d_next_position_ids,
                                      int32_t* d_next_last_token_ids,
                                      int32_t* d_next_sequence_length,
                                      int32_t* d_next_context_lengths,
                                      cudaStream_t stream);

// Performs parallel ArgMax across (cur_k + 1) Target logit rows and warp-ballot
// verification (__ballot_sync + __ffs) against draft_proposals[0 .. cur_k - 1] on the GPU.
cuda::CudaError VerifySpeculativeStep(const float* d_target_logits,
                                      int32_t vocab_size,
                                      int32_t vocab_size_padded,
                                      const int32_t* d_draft_proposals,
                                      int32_t cur_k,
                                      int32_t* d_target_choices_scratch,
                                      SpeculativeVerifyResult* out_verify_result,
                                      cudaStream_t stream);

// Initializes device Paged KV Cache block offsets directly on the GPU (no H2D cudaMemcpy)
cuda::CudaError InitKvCacheBlockOffsets(int32_t* d_offsets,
                                        int32_t active_blocks,
                                        int32_t max_blocks_per_seq,
                                        int32_t num_layers,
                                        cudaStream_t stream);

} // namespace mespdec
