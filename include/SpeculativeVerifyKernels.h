#pragma once

#include <cstdint>
#include "helpers.h"
#include "SamplingParams.h"

namespace mespdec {

// Maximum supported draft tokens per step for constant-memory parameter packs
static constexpr int32_t kMaxSpeculativeDraftLen = 15;

// Compact verification result written directly to mapped ZeroCopy host memory
struct SpeculativeVerifyResult {
    int32_t accepted_tokens[kMaxSpeculativeDraftLen + 1]; // Accepted draft tokens + bonus token
    int32_t target_choices[kMaxSpeculativeDraftLen + 1];  // Greedy Target ArgMax per row [0..K]
    int32_t n_accepted = 0;                               // Number of accepted draft tokens [0..K]
    int32_t next_bonus_token = 0;                         // Mismatched Target token or (K+1)-th bonus token
};

// Phase 3 lossless GPU speculative rejection sampling & residual resampling:
// - d_target_logits: (cur_k + 1) rows of vocab_size_padded FP32 logits
// - d_draft_probs:   cur_k rows of vocab_size FP32 draft distributions (ignored when is_ngram_draft == true)
// - d_target_probs_scratch: (cur_k + 1) rows of vocab_size FP32 scratch for target distributions
// - d_accept_flags_scratch: cur_k uint32_t flags
cuda::CudaError VerifySpeculativeStepStochastic(const float* d_target_logits,
                                                int32_t vocab_size,
                                                int32_t vocab_size_padded,
                                                const int32_t* d_draft_proposals,
                                                const float* d_draft_probs,
                                                bool is_ngram_draft,
                                                int32_t cur_k,
                                                const SamplingParams& params,
                                                uint64_t step_counter,
                                                float* d_target_probs_scratch,
                                                uint32_t* d_accept_flags_scratch,
                                                int32_t* d_target_choices_scratch,
                                                SpeculativeVerifyResult* out_verify_result,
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

} // namespace mespdec
