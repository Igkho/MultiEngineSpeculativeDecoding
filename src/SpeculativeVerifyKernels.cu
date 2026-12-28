#include "SpeculativeVerifyKernels.h"
#include "SamplingKernels.h"
#include "KernelPrimitives.h"
#include "PhiloxRng.h"

using namespace cuda;

namespace mespdec {

using namespace kernels;

namespace {

__global__ void ComputeTargetProbsAndAcceptMaskKernel(const float* __restrict__ d_target_logits,
                                                      int32_t vocab_size,
                                                      int32_t vocab_size_padded,
                                                      const int32_t* __restrict__ d_draft_proposals,
                                                      const float* __restrict__ d_draft_probs,
                                                      bool is_ngram_draft,
                                                      int32_t cur_k,
                                                      SamplingParams params,
                                                      uint64_t step_counter,
                                                      float* __restrict__ d_target_probs,
                                                      uint32_t* __restrict__ d_accept_flags,
                                                      int32_t* __restrict__ d_target_choices) {
    __shared__ float s_reduce[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx_reduce[kMaxWarpsPerBlock];
    __shared__ uint32_t s_hist[kTopPHistBins];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const float* logits_row = d_target_logits + static_cast<size_t>(row) * vocab_size_padded;
    float* target_probs_row = d_target_probs + static_cast<size_t>(row) * vocab_size;

    const int32_t argmax_idx = ComputeFilteredProbsDevice(
        logits_row, vocab_size, params, target_probs_row, s_reduce, s_idx_reduce, s_hist);

    if (tid == 0) {
        d_target_choices[row] = argmax_idx;
        if (row < cur_k) {
            const int32_t draft_tok = d_draft_proposals[row];
            const float p_val = (draft_tok >= 0 && draft_tok < vocab_size) ? target_probs_row[draft_tok] : 0.0f;
            const float q_val = is_ngram_draft
                                    ? 1.0f
                                    : ((draft_tok >= 0 && draft_tok < vocab_size)
                                           ? d_draft_probs[static_cast<size_t>(row) * vocab_size + draft_tok]
                                           : 0.0f);
            Philox4x32State rng = Philox4x32::MakeState(params.seed, step_counter, row, 1U);
            const float u = Philox4x32::Uniform01(rng);
            // Multiplication avoids 0/0 NaN when q_val == 0
            d_accept_flags[row] = (u * q_val <= p_val) ? 1U : 0U;
        }
    }
}

__global__ void ResolveAndSampleBonusKernel(int32_t vocab_size,
                                            const int32_t* __restrict__ d_draft_proposals,
                                            const float* __restrict__ d_draft_probs,
                                            const float* __restrict__ d_target_probs,
                                            const uint32_t* __restrict__ d_accept_flags,
                                            bool is_ngram_draft,
                                            int32_t cur_k,
                                            SamplingParams params,
                                            uint64_t step_counter,
                                            SpeculativeVerifyResult* __restrict__ out_result) {
    __shared__ float s_warp_sum[kMaxWarpsPerBlock];
    __shared__ float s_total_mass;
    __shared__ int32_t s_rejected_idx;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    // First rejected index r in [0 .. cur_k] via warp ballot
    uint32_t reject_mask = 0U;
    if (wid == 0) {
        const bool rejected = (lane < cur_k) && (d_accept_flags[lane] == 0U);
        reject_mask = __ballot_sync(0xFFFFFFFFU, rejected);
        if (lane == 0) {
            s_rejected_idx = (reject_mask == 0U) ? cur_k : (__ffs(reject_mask) - 1);
        }
    }
    __syncthreads();
    const int32_t r = s_rejected_idx;

    const float* p_row = d_target_probs + static_cast<size_t>(r) * vocab_size;
    const float* q_row = (!is_ngram_draft && r < cur_k)
                             ? (d_draft_probs + static_cast<size_t>(r) * vocab_size)
                             : nullptr;
    const int32_t rejected_tok = (r < cur_k) ? d_draft_proposals[r] : -1;

    // Residual mass w(x) = max(0, p(x) - q(x)) if r < cur_k (or p(x) for r == cur_k)
    float local_sum = 0.0f;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float w = p_row[col];
        if (r < cur_k) {
            if (is_ngram_draft) {
                w = (static_cast<int32_t>(col) == rejected_tok) ? 0.0f : w;
            } else {
                w = fmaxf(0.0f, w - q_row[col]);
            }
        }
        local_sum += w;
    }
    local_sum = WarpReduceSum(local_sum);
    if (lane == 0) s_warp_sum[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < kMaxWarpsPerBlock) ? s_warp_sum[lane] : 0.0f;
        s = WarpReduceSum(s);
        if (lane == 0) s_total_mass = s;
    }
    __syncthreads();

    if (tid == 0) {
        Philox4x32State rng = Philox4x32::MakeState(params.seed, step_counter, r, 2U);
        const float u = Philox4x32::Uniform01(rng);
        int32_t bonus = vocab_size - 1;

        if (r == cur_k || s_total_mass <= 1e-7f) {
            // Sample directly from p_r (bonus row or FP32 cancellation fallback)
            float cdf = 0.0f;
            for (int32_t col = 0; col < vocab_size; ++col) {
                cdf += p_row[col];
                if (u <= cdf) {
                    bonus = col;
                    break;
                }
            }
        } else {
            const float target_u = u * s_total_mass;
            float cdf = 0.0f;
            for (int32_t col = 0; col < vocab_size; ++col) {
                float w = p_row[col];
                if (is_ngram_draft) {
                    w = (col == rejected_tok) ? 0.0f : w;
                } else {
                    w = fmaxf(0.0f, w - q_row[col]);
                }
                cdf += w;
                if (target_u <= cdf) {
                    bonus = col;
                    break;
                }
            }
        }

        out_result->n_accepted = r;
        out_result->next_bonus_token = bonus;
        for (int32_t i = 0; i < r; ++i) {
            out_result->accepted_tokens[i] = d_draft_proposals[i];
        }
        out_result->accepted_tokens[r] = bonus;
    }
}

// Warp-ballot speculative verification kernel: finds first mismatch via __ballot_sync + __ffs
__global__ void VerifyDraftTokensKernel(const int32_t* __restrict__ d_draft_proposals,
                                        int32_t cur_k,
                                        const int32_t* __restrict__ d_target_choices,
                                        SpeculativeVerifyResult* __restrict__ out_result) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);

    int32_t target_choice = -1;
    if (lane <= cur_k) {
        target_choice = d_target_choices[lane];
        out_result->target_choices[lane] = target_choice;
    }

    bool is_mismatch = (lane < cur_k) && (target_choice != d_draft_proposals[lane]);
    uint32_t mismatch_mask = __ballot_sync(0xFFFFFFFF, is_mismatch);

    // __ffs returns 1-based index of least significant set bit (or 0 if all cur_k matched)
    int32_t n_accepted = (mismatch_mask == 0) ? cur_k : (__ffs(mismatch_mask) - 1);

    if (lane < n_accepted) {
        out_result->accepted_tokens[lane] = target_choice;
    }

    if (lane == 0) {
        int32_t bonus = d_target_choices[n_accepted];
        out_result->n_accepted = n_accepted;
        out_result->next_bonus_token = bonus;
        out_result->accepted_tokens[n_accepted] = bonus;
    }
}

} // namespace

CudaError VerifySpeculativeStepStochastic(const float* d_target_logits,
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
                                          cudaStream_t stream) {
    if (cur_k <= 0 || cur_k > kMaxSpeculativeDraftLen ||
        d_target_logits == nullptr || d_draft_proposals == nullptr ||
        d_target_probs_scratch == nullptr || d_accept_flags_scratch == nullptr ||
        d_target_choices_scratch == nullptr || out_verify_result == nullptr) {
        CUDA_GENERAL_ERROR("Invalid arguments in VerifySpeculativeStepStochastic");
    }
    if (!is_ngram_draft && d_draft_probs == nullptr) {
        CUDA_GENERAL_ERROR("d_draft_probs required when is_ngram_draft is false");
    }
    const uint32_t num_rows = static_cast<uint32_t>(cur_k + 1);
    ComputeTargetProbsAndAcceptMaskKernel<<<num_rows, kArgMaxBlockThreads, 0, stream>>>(
        d_target_logits, vocab_size, vocab_size_padded,
        d_draft_proposals, d_draft_probs, is_ngram_draft, cur_k,
        params, step_counter,
        d_target_probs_scratch, d_accept_flags_scratch, d_target_choices_scratch);
    CUDA_CHECK_KERNEL(stream);

    ResolveAndSampleBonusKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        vocab_size, d_draft_proposals, d_draft_probs,
        d_target_probs_scratch, d_accept_flags_scratch, is_ngram_draft, cur_k,
        params, step_counter, out_verify_result);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError VerifySpeculativeStep(const float* d_target_logits,
                                int32_t vocab_size,
                                int32_t vocab_size_padded,
                                const int32_t* d_draft_proposals,
                                int32_t cur_k,
                                int32_t* d_target_choices_scratch,
                                SpeculativeVerifyResult* out_verify_result,
                                cudaStream_t stream) {
    if (cur_k <= 0 || cur_k > kMaxSpeculativeDraftLen) {
        CUDA_GENERAL_ERROR("cur_k out of bounds in LaunchVerifySpeculativeStep");
    }

    // Parallel ArgMax across all (cur_k + 1) Target logit rows
    const uint32_t num_rows = static_cast<uint32_t>(cur_k + 1);
    CUDA_TRY(ArgMaxRows(d_target_logits, vocab_size, vocab_size_padded, num_rows,
                        d_target_choices_scratch, stream));

    // Warp-ballot comparison against the K draft proposals
    VerifyDraftTokensKernel<<<1, kWarpSize, 0, stream>>>(
        d_draft_proposals, cur_k, d_target_choices_scratch, out_verify_result);
    CUDA_CHECK_KERNEL(stream);

    return CudaError();
}

} // namespace mespdec
