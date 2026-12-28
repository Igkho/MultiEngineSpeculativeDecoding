#include "StochasticHarness.h"

#include "PhiloxRng.h"

using namespace cuda;

namespace mespdec::test_harness {

namespace {

__global__ void SampleProposalsFromQKernel(const float* __restrict__ d_q_probs,
                                           int32_t vocab_size,
                                           int32_t cur_k,
                                           int32_t num_trials,
                                           uint64_t seed,
                                           int32_t* __restrict__ d_proposals_out) {
    const int32_t trial = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (trial >= num_trials) {
        return;
    }

    Philox4x32State rng = Philox4x32::MakeState(seed, static_cast<uint64_t>(trial), 0, 99U);
    const float u = Philox4x32::Uniform01(rng);

    float cdf = 0.0f;
    int32_t chosen = vocab_size - 1;
    for (int32_t i = 0; i < vocab_size; ++i) {
        cdf += d_q_probs[i];
        if (u <= cdf) {
            chosen = i;
            break;
        }
    }

    int32_t* dst = d_proposals_out + static_cast<size_t>(trial) * cur_k;
    dst[0] = chosen;
    for (int32_t d = 1; d < cur_k; ++d) {
        dst[d] = chosen;
    }
}

__global__ void AccumulateVerifyStatsKernel(const SpeculativeVerifyResult* __restrict__ d_res,
                                            int32_t cur_k,
                                            int32_t vocab_size,
                                            StochasticStatsDevice* __restrict__ d_stats) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }

    const int32_t n_acc = d_res->n_accepted;
    const int32_t first_tok = (n_acc > 0) ? d_res->accepted_tokens[0] : d_res->next_bonus_token;

    if (n_acc >= 0 && n_acc <= cur_k && n_acc <= kMaxSpeculativeDraftLen) {
        atomicAdd(&d_stats->accept_hist[n_acc], 1U);
    }
    if (n_acc > 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats->accepted_trials), 1ULL);
    } else {
        atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats->bonus_trials), 1ULL);
    }
    if (first_tok >= 0 && first_tok < vocab_size && first_tok < 4) {
        atomicAdd(&d_stats->token_counts[first_tok], 1U);
    }
    atomicAdd(reinterpret_cast<unsigned long long*>(&d_stats->total_trials), 1ULL);
}

} // namespace

CudaError LaunchSampleProposalsFromQ(const float* d_q_probs,
                                   int32_t vocab_size,
                                   int32_t cur_k,
                                   int32_t num_trials,
                                   uint64_t seed,
                                   int32_t* d_proposals_out,
                                   cudaStream_t stream) {
    if (d_q_probs == nullptr || d_proposals_out == nullptr || vocab_size <= 0 ||
        cur_k <= 0 || num_trials <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in LaunchSampleProposalsFromQ");
    }
    KernelGrid grid(static_cast<uint32_t>(num_trials), 256);
    SampleProposalsFromQKernel<<<grid.gsize(), grid.bsize(), 0, stream>>>(
        d_q_probs, vocab_size, cur_k, num_trials, seed, d_proposals_out);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError LaunchAccumulateVerifyStats(const SpeculativeVerifyResult* d_verify_result,
                                    int32_t cur_k,
                                    int32_t vocab_size,
                                    StochasticStatsDevice* d_stats,
                                    cudaStream_t stream) {
    if (d_verify_result == nullptr || d_stats == nullptr || cur_k <= 0 || vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in LaunchAccumulateVerifyStats");
    }
    AccumulateVerifyStatsKernel<<<1, 1, 0, stream>>>(
        d_verify_result, cur_k, vocab_size, d_stats);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError LaunchStochasticMonteCarloBatch(const float* d_target_logits,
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
                                          cudaStream_t stream) {
    if (d_target_logits == nullptr || d_trial_proposals == nullptr ||
        d_target_probs_scratch == nullptr || d_accept_flags_scratch == nullptr ||
        d_target_choices_scratch == nullptr || d_verify_result == nullptr ||
        d_stats == nullptr || cur_k <= 0 || num_trials <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in LaunchStochasticMonteCarloBatch");
    }

    CUDA_TRY(cudaMemsetAsync(d_stats, 0, sizeof(StochasticStatsDevice), stream));

    if (!is_ngram_draft) {
        CUDA_TRY(LaunchSampleProposalsFromQ(
            d_q_probs, vocab_size, cur_k, num_trials, proposal_seed, d_trial_proposals, stream));
    }

    // All trials execute on the same stream without host syncs; reuse d_verify_result
    // sequentially after each trial's verification + stat accumulation kernels.
    for (int32_t t = 0; t < num_trials; ++t) {
        const int32_t* prop_ptr = d_trial_proposals + static_cast<size_t>(t) * cur_k;
        CUDA_TRY(VerifySpeculativeStepStochastic(
            d_target_logits, vocab_size, vocab_size_padded,
            prop_ptr, d_q_probs, is_ngram_draft, cur_k,
            params, static_cast<uint64_t>(t),
            d_target_probs_scratch, d_accept_flags_scratch,
            d_target_choices_scratch, d_verify_result, stream));
        CUDA_TRY(LaunchAccumulateVerifyStats(d_verify_result, cur_k, vocab_size, d_stats, stream));
    }

    return CudaError();
}

} // namespace mespdec::test_harness
