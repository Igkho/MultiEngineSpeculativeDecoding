#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "VerificationKernels.h"
#include "helpers.h"

namespace mespdec::test_harness {

struct StochasticStatsDevice {
    uint32_t token_counts[4]{};     // Counts for tokens [0..3]
    uint32_t accept_hist[16]{};     // Histogram for n_accepted in [0..kMaxSpeculativeDraftLen]
    uint64_t accepted_trials = 0;
    uint64_t bonus_trials = 0;
    uint64_t total_trials = 0;
};

// Pre-draws kTrials proposals from q_probs[0..vocab_size-1] on device using Philox4x32
// (zero host sync). Writes into d_proposals_out[t * cur_k + 0] (cur_k == 1 for harness).
cuda::CudaError LaunchSampleProposalsFromQ(const float* d_q_probs,
                                         int32_t vocab_size,
                                         int32_t cur_k,
                                         int32_t num_trials,
                                         uint64_t seed,
                                         int32_t* d_proposals_out,
                                         cudaStream_t stream);

// Accumulates first emitted token count, n_accepted histogram, and accepted/bonus counters
// from a SpeculativeVerifyResult on the same stream (zero host sync).
cuda::CudaError LaunchAccumulateVerifyStats(const SpeculativeVerifyResult* d_verify_result,
                                          int32_t cur_k,
                                          int32_t vocab_size,
                                          StochasticStatsDevice* d_stats,
                                          cudaStream_t stream);

// Runs N trials of [sample proposal ~ q] -> [VerifySpeculativeStepStochastic] -> [accumulate stats]
// on `stream` with zero per-trial host syncs. Caller does one cudaStreamSynchronize(stream) after.
cuda::CudaError LaunchStochasticMonteCarloBatch(const float* d_target_logits,
                                                const float* d_q_probs,
                                                int32_t vocab_size,
                                                int32_t vocab_size_padded,
                                                bool is_ngram_draft,
                                                int32_t cur_k,
                                                int32_t num_trials,
                                                const SamplingParams& params,
                                                uint64_t proposal_seed,
                                                int32_t* d_trial_proposals,
                                                float* d_target_probs_scratch,
                                                uint32_t* d_accept_flags_scratch,
                                                int32_t* d_target_choices_scratch,
                                                SpeculativeVerifyResult* d_verify_result,
                                                StochasticStatsDevice* d_stats,
                                                cudaStream_t stream);

} // namespace mespdec::test_harness