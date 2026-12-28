#include "VerificationKernels.h"
#include "KernelPrimitives.h"
#include <cfloat>

using namespace cuda;

namespace mespdec {

using namespace kernels;

namespace {


__global__ void SampleFromLogitsFilteredKernel(const float* __restrict__ d_logits_row,
                                               int32_t vocab_size,
                                               float inv_temp,
                                               int32_t top_k,
                                               float top_p,
                                               uint64_t seed,
                                               uint64_t step_counter,
                                               int32_t row_idx,
                                               int32_t* __restrict__ out_token_ptr,
                                               float* __restrict__ out_probs) {
    __shared__ float s_reduce[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx_reduce[kMaxWarpsPerBlock];
    __shared__ float s_scalar;
    __shared__ int32_t s_argmax_idx;
    __shared__ uint32_t s_hist[kTopPHistBins];
    __shared__ float s_p_cutoff;
    __shared__ int32_t s_chosen;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    // Step 0: Optional top_k cutoff (applied before softmax/top_p)
    const float top_k_cutoff = FindTopKThreshold(d_logits_row, vocab_size, inv_temp, top_k, s_reduce);

    // Pass 1: Max scaled logit & active argmax (guarantees top-1 is never pruned by top_p)
    float local_max = -FLT_MAX;
    int32_t local_idx = 0;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
        if (v < top_k_cutoff) {
            v = -FLT_MAX;
        }
        ReduceMaxPair(local_max, local_idx, v, col);
    }
    WarpReduceArgMax(local_max, local_idx);
    // if (lane == 0) {
    //     s_reduce[wid] = local_max;
    //     s_reduce[wid + kMaxWarpsPerBlock / 2] = 0.0f; // unused guard
    // }
    if (lane == 0) {
        s_reduce[wid] = local_max;
        s_idx_reduce[wid] = local_idx;
    }
    __syncthreads();
    if (wid == 0) {
        float m = (lane < kMaxWarpsPerBlock) ? s_reduce[lane] : -FLT_MAX;
        int32_t idx = (lane < kMaxWarpsPerBlock) ? s_idx_reduce[lane] : 0;
        WarpReduceArgMax(m, idx);
        if (lane == 0) {
            s_scalar = m;
            s_argmax_idx = idx;
        }
    }
    __syncthreads();
    const float max_scaled = s_scalar;
    const int32_t argmax_idx = s_argmax_idx;

    // Pass 2: Unnormalized exp sum over top_k-filtered logits
    float local_sum = 0.0f;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
        float e = (v < top_k_cutoff || !isfinite(max_scaled)) ? 0.0f : expf(v - max_scaled);
        local_sum += e;
        if (out_probs != nullptr) {
            out_probs[col] = e;
        }
    }
    local_sum = WarpReduceSum(local_sum);
    if (lane == 0) s_reduce[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < kMaxWarpsPerBlock) ? s_reduce[lane] : 0.0f;
        sum = WarpReduceSum(sum);
        if (lane == 0) s_scalar = sum;
    }
    __syncthreads();
    const float total_exp = s_scalar;

    // Pass 3: Sort-free top_p (nucleus) cutoff via 256-bin histogram on [0, 1] probabilities
    float p_cutoff = 0.0f;
    if (top_p < 1.0f && total_exp > 0.0f && isfinite(total_exp)) {
        for (int32_t b = tid; b < kTopPHistBins; b += kArgMaxBlockThreads) {
            s_hist[b] = 0U;
        }
        __syncthreads();

        const float inv_total = 1.0f / total_exp;
        for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
            float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
            float p = (v < top_k_cutoff) ? 0.0f : (expf(v - max_scaled) * inv_total);
            int32_t bin = static_cast<int32_t>(p * static_cast<float>(kTopPHistBins - 1));
            bin = max(0, min(kTopPHistBins - 1, bin));
            atomicAdd(&s_hist[bin], 1U);
        }
        __syncthreads();

        if (tid == 0) {
            // Walk bins from highest probability (255) down to 0 until cumulative mass >= top_p.
            // Approximate bin mass by bin_center * count for fast cutoff selection.
            float acc = 0.0f;
            int32_t cutoff_bin = 0;
            for (int32_t b = kTopPHistBins - 1; b >= 0; --b) {
                const float bin_prob = (static_cast<float>(b) + 0.5f) / static_cast<float>(kTopPHistBins);
                acc += bin_prob * static_cast<float>(s_hist[b]);
                if (acc >= top_p) {
                    cutoff_bin = b;
                    break;
                }
            }
            s_p_cutoff = static_cast<float>(cutoff_bin) / static_cast<float>(kTopPHistBins);
        }
        __syncthreads();
        p_cutoff = s_p_cutoff;
    }

    // Pass 4: Apply top_p mask (always keeping argmax_idx) & compute renormalized sum
    const float inv_total_pass4 = (total_exp > 0.0f && isfinite(total_exp)) ? (1.0f / total_exp) : 0.0f;
    float filtered_sum = 0.0f;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float p = 0.0f;
        if (inv_total_pass4 > 0.0f) {
            float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
            p = (v < top_k_cutoff) ? 0.0f : (expf(v - max_scaled) * inv_total_pass4);
            if (top_p < 1.0f && p < p_cutoff && col != argmax_idx) {
                p = 0.0f;
            }
        }
        filtered_sum += p;
        if (out_probs != nullptr) {
            out_probs[col] = p;
        }
    }
    filtered_sum = WarpReduceSum(filtered_sum);
    if (lane == 0) s_reduce[wid] = filtered_sum;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < kMaxWarpsPerBlock) ? s_reduce[lane] : 0.0f;
        sum = WarpReduceSum(sum);
        if (lane == 0) s_scalar = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    const float inv_filtered_sum = s_scalar;

    if (out_probs != nullptr) {
        for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
            out_probs[col] *= inv_filtered_sum;
        }
        __syncthreads();
    }

    // Pass 5: Deterministic Philox4x32-10 inverse-CDF sampling over filtered distribution
    if (tid == 0) {
        if (inv_filtered_sum <= 0.0f) {
            s_chosen = argmax_idx;
        } else {
            Philox4x32State rng = Philox4x32::MakeState(seed, step_counter, row_idx, /*sub_idx=*/0U);
            const float u = Philox4x32::Uniform01(rng);
            float cdf = 0.0f;
            int32_t chosen = argmax_idx;
            for (int32_t col = 0; col < vocab_size; ++col) {
                float p = 0.0f;
                if (out_probs != nullptr) {
                    p = out_probs[col];
                } else {
                    float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
                    p = (v < top_k_cutoff) ? 0.0f : (expf(v - max_scaled) * inv_total_pass4);
                    if (top_p < 1.0f && p < p_cutoff && col != argmax_idx) {
                        p = 0.0f;
                    }
                    p *= inv_filtered_sum;
                }
                cdf += p;
                if (u <= cdf) {
                    chosen = col;
                    break;
                }
            }
            s_chosen = chosen;
        }
        out_token_ptr[0] = s_chosen;
    }
}

__global__ void SampleAndPrepareDraftKernel(const float* __restrict__ d_logits_row,
                                            int32_t vocab_size,
                                            SamplingParams params,
                                            uint64_t step_counter,
                                            int32_t row_idx,
                                            int32_t* __restrict__ out_token_ptr,
                                            float* __restrict__ out_probs,
                                            int32_t next_past_kv_len,
                                            int32_t next_total_seq_len,
                                            int32_t next_ctx_len,
                                            int32_t* __restrict__ d_next_input_ids,
                                            int32_t* __restrict__ d_next_position_ids,
                                            int32_t* __restrict__ d_next_last_token_ids,
                                            int32_t* __restrict__ d_next_sequence_length,
                                            int32_t* __restrict__ d_next_context_lengths) {
    __shared__ float s_reduce[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx_reduce[kMaxWarpsPerBlock];
    __shared__ uint32_t s_hist[kTopPHistBins];
    __shared__ float s_row_probs[kArgMaxBlockThreads]; // fallback only if out_probs == nullptr

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float* probs_ptr = (out_probs != nullptr) ? out_probs : s_row_probs;

    // Note: if out_probs is nullptr and vocab_size > kArgMaxBlockThreads, callers should pass
    // a pre-allocated d_draft_probs_[step * vocab_size] buffer.
    const int32_t argmax_idx = ComputeFilteredProbsDevice(
        d_logits_row, vocab_size, params, probs_ptr, s_reduce, s_idx_reduce, s_hist);

    if (tid == 0) {
        int32_t chosen = argmax_idx;
        if (!params.IsGreedy()) {
            Philox4x32State rng = Philox4x32::MakeState(params.seed, step_counter, row_idx, 0U);
            const float u = Philox4x32::Uniform01(rng);
            float cdf = 0.0f;
            chosen = vocab_size - 1;
            for (int32_t col = 0; col < vocab_size; ++col) {
                cdf += probs_ptr[col];
                if (u <= cdf) {
                    chosen = col;
                    break;
                }
            }
        }
        out_token_ptr[0] = chosen;
        d_next_input_ids[0] = chosen;
        d_next_position_ids[0] = next_past_kv_len;
        d_next_last_token_ids[0] = 1;
        d_next_sequence_length[0] = next_total_seq_len;
        d_next_context_lengths[0] = next_ctx_len;
    }
}

// Multi-block parallel ArgMax kernel: 1 threadblock per logit row
// Uses 128-bit float4 vectorized loads for aligned vocabulary slices and masks indices >= vocab_size.
__global__ void ArgMaxRowsKernel(const float* __restrict__ d_logits,
                                 int32_t vocab_size,
                                 int32_t vocab_size_padded,
                                 int32_t* __restrict__ d_out_tokens) {
    __shared__ float s_val[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx[kMaxWarpsPerBlock];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    const float* row_ptr = d_logits + static_cast<size_t>(row) * vocab_size_padded;

    float local_max = -FLT_MAX;
    int32_t local_idx = 0;

    // Vectorized float4 scan over the 16-byte aligned portion of active vocabulary
    const int32_t vec_limit = vocab_size / 4;
    const float4* row_vec = reinterpret_cast<const float4*>(row_ptr);

    for (int32_t v = tid; v < vec_limit; v += kArgMaxBlockThreads) {
        float4 pack = row_vec[v];
        int32_t base_col = v * 4;
        ReduceMaxPair(local_max, local_idx, pack.x, base_col + 0);
        ReduceMaxPair(local_max, local_idx, pack.y, base_col + 1);
        ReduceMaxPair(local_max, local_idx, pack.z, base_col + 2);
        ReduceMaxPair(local_max, local_idx, pack.w, base_col + 3);
    }

    // Scalar tail for remaining active vocabulary columns (< vocab_size)
    for (int32_t col = vec_limit * 4 + tid; col < vocab_size; col += kArgMaxBlockThreads) {
        ReduceMaxPair(local_max, local_idx, row_ptr[col], col);
    }

    // 1. Warp-level reduction
    WarpReduceArgMax(local_max, local_idx);
    if (lane == 0) {
        s_val[wid] = local_max;
        s_idx[wid] = local_idx;
    }
    __syncthreads();

    // 2. Block-level reduction on Warp 0
    if (wid == 0) {
        float block_max = (lane < kMaxWarpsPerBlock) ? s_val[lane] : -FLT_MAX;
        int32_t block_idx = (lane < kMaxWarpsPerBlock) ? s_idx[lane] : 0;
        WarpReduceArgMax(block_max, block_idx);
        if (lane == 0) {
            d_out_tokens[row] = block_idx;
        }
    }
}

// Fused ArgMax + Next Draft Input Preparation Kernel (eliminates PrepareDraftForwardFromDeviceKernel launch)
__global__ void ArgMaxAndPrepareDraftKernel(const float* __restrict__ d_logits_row,
                                            int32_t vocab_size,
                                            int32_t* __restrict__ d_out_token,
                                            int32_t next_past_kv_len,
                                            int32_t next_total_seq_len,
                                            int32_t next_ctx_len,
                                            int32_t* __restrict__ d_next_input_ids,
                                            int32_t* __restrict__ d_next_position_ids,
                                            int32_t* __restrict__ d_next_last_token_ids,
                                            int32_t* __restrict__ d_next_sequence_length,
                                            int32_t* __restrict__ d_next_context_lengths) {
    __shared__ float s_val[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx[kMaxWarpsPerBlock];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    float local_max = -FLT_MAX;
    int32_t local_idx = 0;

    const int32_t vec_limit = vocab_size / 4;
    const float4* row_vec = reinterpret_cast<const float4*>(d_logits_row);

    for (int32_t v = tid; v < vec_limit; v += kArgMaxBlockThreads) {
        float4 pack = row_vec[v];
        int32_t base_col = v * 4;
        ReduceMaxPair(local_max, local_idx, pack.x, base_col + 0);
        ReduceMaxPair(local_max, local_idx, pack.y, base_col + 1);
        ReduceMaxPair(local_max, local_idx, pack.z, base_col + 2);
        ReduceMaxPair(local_max, local_idx, pack.w, base_col + 3);
    }

    for (int32_t col = vec_limit * 4 + tid; col < vocab_size; col += kArgMaxBlockThreads) {
        ReduceMaxPair(local_max, local_idx, d_logits_row[col], col);
    }

    WarpReduceArgMax(local_max, local_idx);
    if (lane == 0) {
        s_val[wid] = local_max;
        s_idx[wid] = local_idx;
    }
    __syncthreads();

    if (wid == 0) {
        float block_max = (lane < kMaxWarpsPerBlock) ? s_val[lane] : -FLT_MAX;
        int32_t block_idx = (lane < kMaxWarpsPerBlock) ? s_idx[lane] : 0;
        WarpReduceArgMax(block_max, block_idx);
        if (lane == 0) {
            d_out_token[0] = block_idx;
            d_next_input_ids[0] = block_idx;
            d_next_position_ids[0] = next_past_kv_len;
            d_next_last_token_ids[0] = 1;
            d_next_sequence_length[0] = next_total_seq_len;
            d_next_context_lengths[0] = next_ctx_len;
        }
    }
}

} // namespace

CudaError ArgMaxSingleRow(const float* d_logits_row,
                          int32_t vocab_size,
                          int32_t* out_token_ptr,
                          cudaStream_t stream) {
    return ArgMaxRows(d_logits_row, vocab_size, vocab_size, 1, out_token_ptr, stream);
}

CudaError ArgMaxRows(const float* d_logits_row,
                     int32_t vocab_size,
                     int32_t vocab_size_padded,
                     uint32_t num_rows,
                     int32_t* out_token_ptr,
                     cudaStream_t stream) {
    ArgMaxRowsKernel<<<num_rows, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, vocab_size_padded, out_token_ptr);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError SampleTokenWithParams(const float* d_logits_row,
                                int32_t vocab_size,
                                const SamplingParams& params,
                                uint64_t step_counter,
                                int32_t row_idx,
                                int32_t* out_token_ptr,
                                float* out_probs,
                                cudaStream_t stream) {
    if (d_logits_row == nullptr || out_token_ptr == nullptr || vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in SampleTokenWithParams");
    }
    if (params.IsGreedy()) {
        return ArgMaxSingleRow(d_logits_row, vocab_size, out_token_ptr, stream);
    }

    const float inv_temp = 1.0f / params.temperature;
    const float clamped_top_p = (params.top_p <= 0.0f || params.top_p > 1.0f) ? 1.0f : params.top_p;
    SampleFromLogitsFilteredKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, inv_temp, params.top_k, clamped_top_p,
        params.seed, step_counter, row_idx, out_token_ptr, out_probs);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError SampleTokenFromLogits(const float* d_logits_row,
                                int32_t vocab_size,
                                float temperature,
                                uint64_t seed,
                                uint64_t step_counter,
                                int32_t row_idx,
                                int32_t* out_token_ptr,
                                float* out_probs,
                                cudaStream_t stream) {
    SamplingParams params{};
    params.temperature = temperature;
    params.top_k = 0;
    params.top_p = 1.0f;
    params.seed = seed;
    return SampleTokenWithParams(d_logits_row, vocab_size, params,
                                 step_counter, row_idx, out_token_ptr, out_probs, stream);
}

CudaError SampleAndPrepareDraft(const float* d_logits_row,
                                int32_t vocab_size,
                                const SamplingParams& params,
                                uint64_t step_counter,
                                int32_t row_idx,
                                int32_t* out_token_ptr,
                                float* out_probs,
                                int32_t next_past_kv_len,
                                int32_t next_total_seq_len,
                                int32_t next_ctx_len,
                                int32_t* d_next_input_ids,
                                int32_t* d_next_position_ids,
                                int32_t* d_next_last_token_ids,
                                int32_t* d_next_sequence_length,
                                int32_t* d_next_context_lengths,
                                cudaStream_t stream) {
    if (d_logits_row == nullptr || out_token_ptr == nullptr || vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in SampleAndPrepareDraft");
    }
    SampleAndPrepareDraftKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, params, step_counter, row_idx,
        out_token_ptr, out_probs,
        next_past_kv_len, next_total_seq_len, next_ctx_len,
        d_next_input_ids, d_next_position_ids, d_next_last_token_ids,
        d_next_sequence_length, d_next_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError ArgMaxAndPrepareDraft(const float* d_logits_row,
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
                                cudaStream_t stream) {
    ArgMaxAndPrepareDraftKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, out_token_ptr,
        next_past_kv_len, next_total_seq_len, next_ctx_len,
        d_next_input_ids, d_next_position_ids, d_next_last_token_ids,
        d_next_sequence_length, d_next_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

} // namespace mespdec
