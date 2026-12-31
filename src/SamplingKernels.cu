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
    __shared__ uint32_t s_hist[kTopPHistBins];
    // Reuse shared tile-CDF scratch for parallel inverse-CDF over vocabulary.
    __shared__ float s_tile_cdf[256];
    // Bounded shared fallback buffer only safe when caller provides out_probs for large vocabs.
    __shared__ float s_row_probs[kArgMaxBlockThreads];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Reconstruct SamplingParams from kernel arguments for the shared filtering contract.
    SamplingParams params{};
    params.temperature = (inv_temp > 0.0f) ? (1.0f / inv_temp) : 0.0f;
    params.top_k = top_k;
    params.top_p = top_p;
    params.seed = seed;

    // Compute filtered probabilities once instead of repeating expf() and histogram passes.
    float* probs_ptr = (out_probs != nullptr) ? out_probs : s_row_probs;
    const int32_t argmax_idx = ComputeFilteredProbsDevice(
        d_logits_row, vocab_size, params, probs_ptr, s_reduce, s_idx_reduce, s_hist);

    // Sample with Option-A parallel inverse-CDF instead of a serial tid == 0 loop.
    Philox4x32State rng = Philox4x32::MakeState(seed, step_counter, row_idx, /*sub_idx=*/0U);
    const float u = Philox4x32::Uniform01(rng);
    const int32_t chosen = SampleInverseCdfParallelDevice(
        probs_ptr,
        nullptr,
        /*use_residual=*/false,
        /*is_ngram_draft=*/false,
        -1,
        vocab_size,
        u,
        argmax_idx,
        s_reduce,
        s_tile_cdf);

    if (tid == 0) {
        out_token_ptr[0] = chosen;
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
    __shared__ float s_tile_cdf[256]; // Shared tile-CDF scratch for parallel inverse-CDF over vocabulary.
    __shared__ float s_row_probs[kArgMaxBlockThreads]; // fallback only if out_probs == nullptr

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const bool can_sample_probs = (out_probs != nullptr) || (vocab_size <= kArgMaxBlockThreads);
    float* probs_ptr = (out_probs != nullptr) ? out_probs : s_row_probs;

    // Note: if out_probs is nullptr and vocab_size > kArgMaxBlockThreads, callers should pass
    // a pre-allocated d_draft_probs_[step * vocab_size] buffer.
    const int32_t argmax_idx = ComputeFilteredProbsDevice(
        d_logits_row, vocab_size, params, probs_ptr, s_reduce, s_idx_reduce, s_hist);

    int32_t chosen = argmax_idx;
    if (!params.IsGreedy() && can_sample_probs) {
        Philox4x32State rng = Philox4x32::MakeState(params.seed, step_counter, row_idx, 0U);
        const float u = Philox4x32::Uniform01(rng);
        chosen = SampleInverseCdfParallelDevice(
            probs_ptr,
            nullptr,
            /*use_residual=*/false,
            /*is_ngram_draft=*/false,
            -1,
            vocab_size,
            u,
            vocab_size - 1,
            s_reduce,
            s_tile_cdf);
    }
    if (tid == 0) {
        out_token_ptr[0] = chosen;
        // Skip writing next-step draft metadata when caller signals no follow-up step.
        if (next_past_kv_len >= 0) {
            d_next_input_ids[0] = chosen;
            d_next_position_ids[0] = next_past_kv_len;
            d_next_last_token_ids[0] = 1;
            d_next_sequence_length[0] = next_total_seq_len;
            d_next_context_lengths[0] = next_ctx_len;
        }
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
                                cudaStream_t stream,
                                TwoStageSamplingScratch* scratch) {
    if (d_logits_row == nullptr || out_token_ptr == nullptr || vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in SampleTokenWithParams");
    }
    if (params.IsGreedy()) {
        return ArgMaxSingleRow(d_logits_row, vocab_size, out_token_ptr, stream);
    }
    if (scratch != nullptr && scratch->initialized) {
        return SampleTwoStageMultiBlock(
            d_logits_row, vocab_size, params, step_counter, row_idx,
            out_token_ptr, out_probs, stream, scratch, false);
    }
    if (out_probs == nullptr && vocab_size > kArgMaxBlockThreads) {
        CUDA_GENERAL_ERROR("SampleTokenWithParams requires non-null out_probs when vocab_size > kArgMaxBlockThreads");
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
                                cudaStream_t stream,
                                TwoStageSamplingScratch* scratch,
                                bool prepare_next_step) {
    if (d_logits_row == nullptr || out_token_ptr == nullptr || vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in SampleAndPrepareDraft");
    }
    if (scratch != nullptr && scratch->initialized) {
        return SampleTwoStageMultiBlock(d_logits_row, vocab_size, params, step_counter, row_idx,
                                        out_token_ptr, out_probs, stream, scratch, prepare_next_step,
                                        next_past_kv_len, next_total_seq_len, next_ctx_len,
                                        d_next_input_ids, d_next_position_ids,
                                        d_next_last_token_ids, d_next_sequence_length,
                                        d_next_context_lengths);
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

namespace {

// Shared device-side finalize/stage kernels for zero-DtoH two-stage sampling.
__global__ void Stage1MinMaxKernel(const float* __restrict__ logits,
                                   int32_t vocab_size,
                                   float inv_temp,
                                   float* __restrict__ out_min,
                                   float* __restrict__ out_max,
                                   int32_t* __restrict__ out_argmax_idx) {
    __shared__ float s_min[kMaxWarpsPerBlock];
    __shared__ float s_max[kMaxWarpsPerBlock];
    __shared__ int32_t s_idx[kMaxWarpsPerBlock];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    int32_t lidx = 0;

    // Accumulate per-block min, max, and lowest-index argmax via the shared block primitive.
    MinMaxArgMaxState local_st{lmin, lmax, lidx};
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + tid;
         col < vocab_size; col += stride) {
        const float raw = logits[col];
        const float v = isfinite(raw) ? (raw * inv_temp) : -FLT_MAX;
        local_st.min_val = fminf(local_st.min_val, v);
        ReduceMaxPair(local_st.max_val, local_st.argmax_idx, v, col);
    }
    const MinMaxArgMaxState block_st = BlockReduceMinMaxArgMax(local_st, s_min, s_max, s_idx);
    if (tid == 0) {
        out_min[blockIdx.x] = block_st.min_val;
        out_max[blockIdx.x] = block_st.max_val;
        out_argmax_idx[blockIdx.x] = block_st.argmax_idx;
    }
}

__global__ void FinalizeMinMaxKernel(const float* __restrict__ block_min,
                                     const float* __restrict__ block_max,
                                     const int32_t* __restrict__ block_argmax_idx,
                                     int32_t num_blocks,
                                     int32_t top_k,
                                     int32_t vocab_size,
                                     float* __restrict__ d_lo,
                                     float* __restrict__ d_hi,
                                     int32_t* __restrict__ d_argmax_idx,
                                     float* __restrict__ d_top_k_lo,
                                     float* __restrict__ d_top_k_hi,
                                     float* __restrict__ d_top_k_cutoff) {
    if (threadIdx.x != 0) return;

    float lo = FLT_MAX;
    float hi = -FLT_MAX;
    int32_t argmax_idx = 0;

    for (int32_t b = 0; b < num_blocks; ++b) {
        lo = fminf(lo, block_min[b]);
        ReduceMaxPair(hi, argmax_idx, block_max[b], block_argmax_idx[b]);
    }

    d_lo[0] = lo;
    d_hi[0] = hi;
    d_argmax_idx[0] = argmax_idx;
    d_top_k_lo[0] = lo;
    d_top_k_hi[0] = hi;
    d_top_k_cutoff[0] = (top_k > 0 && top_k < vocab_size) ? lo : -FLT_MAX;
}

__global__ void InitTopKMidKernel(const float* __restrict__ d_lo,
                                  const float* __restrict__ d_hi,
                                  float* __restrict__ d_mid) {
    if (threadIdx.x == 0) {
        d_mid[0] = 0.5f * (d_lo[0] + d_hi[0]);
    }
}

__global__ void Stage1CountAboveKernel(const float* __restrict__ logits,
                                       int32_t vocab_size,
                                       float inv_temp,
                                       const float* __restrict__ d_mid,
                                       int32_t* __restrict__ out_cnt) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;
    const float mid = d_mid[0];

    int32_t cnt = 0;
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + tid;
         col < vocab_size; col += stride) {
        const float raw = logits[col];
        const float v = isfinite(raw) ? (raw * inv_temp) : -FLT_MAX;
        if (v >= mid) ++cnt;
    }
    // Sum per-thread threshold counts across the block using the templated sum primitive.
    __shared__ float s_warp_sum[kMaxWarpsPerBlock];
    const float block_cnt = BlockReduceFloat(static_cast<float>(cnt), s_warp_sum, 0.0f, SumFloatOp{});
    if (tid == 0) {
        out_cnt[blockIdx.x] = static_cast<int32_t>(block_cnt);
    }
}

__global__ void UpdateTopKBoundsKernel(const int32_t* __restrict__ block_cnt,
                                       int32_t num_blocks,
                                       int32_t top_k,
                                       float* __restrict__ d_lo,
                                       float* __restrict__ d_hi,
                                       const float* __restrict__ d_mid,
                                       int32_t* __restrict__ d_tot_cnt) {
    if (threadIdx.x != 0) return;

    int32_t tot = 0;
    for (int32_t b = 0; b < num_blocks; ++b) tot += block_cnt[b];
    d_tot_cnt[0] = tot;

    const float mid = d_mid[0];
    float lo = d_lo[0];
    float hi = d_hi[0];
    if (tot >= top_k) lo = mid;
    else hi = mid;

    d_lo[0] = lo;
    d_hi[0] = hi;
}

__global__ void FinalizeTopKCutoffKernel(const float* __restrict__ d_lo,
                                         float* __restrict__ d_cutoff) {
    if (threadIdx.x == 0) {
        d_cutoff[0] = d_lo[0];
    }
}

__global__ void Stage1ExpAndSumKernel(const float* __restrict__ logits,
                                      int32_t vocab_size,
                                      float inv_temp,
                                      const float* __restrict__ d_max_scaled,
                                      const float* __restrict__ d_top_k_cutoff,
                                      float* __restrict__ out_probs,
                                      float* __restrict__ out_block_sum) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;

    const float max_scaled = d_max_scaled[0];
    const float top_k_cutoff = d_top_k_cutoff[0];

    float lsum = 0.0f;
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + tid;
         col < vocab_size; col += stride) {
        const float raw = logits[col];
        const float v = isfinite(raw) ? (raw * inv_temp) : -FLT_MAX;
        const float e = (v < top_k_cutoff || !isfinite(max_scaled)) ? 0.0f : expf(v - max_scaled);
        out_probs[col] = e;
        lsum += e;
    }
    // Reduce per-block unnormalized exp sums via the templated sum primitive.
    __shared__ float s_warp_sum[kMaxWarpsPerBlock];
    const float tot = BlockReduceFloat(lsum, s_warp_sum, 0.0f, SumFloatOp{});
    if (tid == 0) {
        out_block_sum[blockIdx.x] = tot;
    }
}

__global__ void ReduceSumAndInvKernel(const float* __restrict__ block_sums,
                                      int32_t num_blocks,
                                      float* __restrict__ d_sum,
                                      float* __restrict__ d_inv_sum) {
    if (threadIdx.x != 0) return;

    double total = 0.0;
    for (int32_t b = 0; b < num_blocks; ++b) {
        total += static_cast<double>(block_sums[b]);
    }
    d_sum[0] = static_cast<float>(total);
    d_inv_sum[0] = (total > 0.0 && isfinite(total)) ? static_cast<float>(1.0 / total) : 0.0f;
}

__global__ void Stage1TopPHistKernel(const float* __restrict__ probs,
                                     int32_t vocab_size,
                                     const float* __restrict__ d_inv_total,
                                     uint32_t* __restrict__ global_hist) {
    __shared__ uint32_t s_hist[TwoStageSamplingScratch::kHistBins];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    for (int32_t b = tid; b < TwoStageSamplingScratch::kHistBins; b += kArgMaxBlockThreads) s_hist[b] = 0U;
    __syncthreads();

    const float inv_total = d_inv_total[0];
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + tid;
         col < vocab_size; col += stride) {
        const float p = probs[col] * inv_total;
        int32_t bin = static_cast<int32_t>(p * static_cast<float>(TwoStageSamplingScratch::kHistBins - 1));
        bin = max(0, min(TwoStageSamplingScratch::kHistBins - 1, bin));
        atomicAdd(&s_hist[bin], 1U);
    }
    __syncthreads();

    for (int32_t b = tid; b < TwoStageSamplingScratch::kHistBins; b += kArgMaxBlockThreads) {
        if (s_hist[b] != 0U) atomicAdd(&global_hist[b], s_hist[b]);
    }
}

__global__ void ResolveTopPKernel(const uint32_t* __restrict__ global_hist,
                                  float top_p,
                                  float* __restrict__ d_p_cutoff) {
    if (threadIdx.x != 0) return;

    float acc = 0.0f;
    int32_t cutoff_bin = 0;
    for (int32_t b = TwoStageSamplingScratch::kHistBins - 1; b >= 0; --b) {
        acc += ((static_cast<float>(b) + 0.5f) / static_cast<float>(TwoStageSamplingScratch::kHistBins)) *
               static_cast<float>(global_hist[b]);
        if (acc >= top_p) {
            cutoff_bin = b;
            break;
        }
    }
    d_p_cutoff[0] = static_cast<float>(cutoff_bin) / static_cast<float>(TwoStageSamplingScratch::kHistBins);
}

__global__ void Stage1MaskAndSumKernel(float* __restrict__ probs,
                                       int32_t vocab_size,
                                       const float* __restrict__ d_inv_total,
                                       const float* __restrict__ d_p_cutoff,
                                       float top_p,
                                       const int32_t* __restrict__ d_argmax_idx,
                                       float* __restrict__ out_kept_sum) {
//    __shared__ float s_sum[kMaxWarpsPerBlock];
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;

    const float inv_total = d_inv_total[0];
    const float p_cutoff = (top_p < 1.0f) ? d_p_cutoff[0] : 0.0f;
    const int32_t argmax_idx = d_argmax_idx[0];

    float lsum = 0.0f;
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + tid;
         col < vocab_size; col += stride) {
        float p = (inv_total > 0.0f) ? (probs[col] * inv_total) : 0.0f;
        if (top_p < 1.0f && p < p_cutoff && col != argmax_idx) p = 0.0f;
        probs[col] = p;
        lsum += p;
    }
    // Reduce per-block kept probability mass via the templated sum primitive.
    __shared__ float s_warp_sum[kMaxWarpsPerBlock];
    const float tot = BlockReduceFloat(lsum, s_warp_sum, 0.0f, SumFloatOp{});
    if (tid == 0) {
        out_kept_sum[blockIdx.x] = tot;
    }
}

__global__ void Stage1ScaleKernel(float* __restrict__ probs,
                                  int32_t vocab_size,
                                  const float* __restrict__ d_inv_kept) {
    const float inv_kept = d_inv_kept[0];
    if (!(inv_kept > 0.0f)) return;

    const int32_t stride = static_cast<int32_t>(gridDim.x) * kArgMaxBlockThreads;
    for (int32_t col = static_cast<int32_t>(blockIdx.x) * kArgMaxBlockThreads + static_cast<int32_t>(threadIdx.x);
         col < vocab_size; col += stride) {
        probs[col] *= inv_kept;
    }
}

// Compute per-tile probability mass across CTAs so Stage2SampleKernel skips the serial Pass-1 tile loop.
__global__ void Stage1TileSumsKernel(const float* __restrict__ probs,
                                     int32_t vocab_size,
                                     int32_t tile_span,
                                     float* __restrict__ out_tile_sums) {
    const int32_t tile = static_cast<int32_t>(blockIdx.x);
    const int32_t base = tile * tile_span;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    float local_sum = 0.0f;
    for (int32_t off = tid; off < tile_span && (base + off) < vocab_size; off += kArgMaxBlockThreads) {
        const float p = probs[base + off];
        // probs is already masked/renormalized; guard only against NaN/negatives.
        local_sum += (p > 0.0f && p == p) ? p : 0.0f;
    }
    __shared__ float s_warp_sum[kMaxWarpsPerBlock];
    const float tile_sum = BlockReduceFloat(local_sum, s_warp_sum, 0.0f, SumFloatOp{});
    if (tid == 0) {
        out_tile_sums[tile] = tile_sum;
    }
}

// Unified Stage-2 sampler consuming precomputed tile masses and writing optional next-step draft tensors.
__global__ void Stage2SampleKernel(const float* __restrict__ probs,
                                   int32_t vocab_size,
                                   const int32_t* __restrict__ d_argmax_idx,
                                   SamplingParams params,
                                   uint64_t step_counter,
                                   int32_t row_idx,
                                   int32_t* __restrict__ out_token_ptr,
                                   float* __restrict__ tile_cdf_inout,
                                   int32_t num_tiles,
                                   bool prepare_next_step,
                                   int32_t next_past_kv_len,
                                   int32_t next_total_seq_len,
                                   int32_t next_ctx_len,
                                   int32_t* __restrict__ d_next_input_ids,
                                   int32_t* __restrict__ d_next_position_ids,
                                   int32_t* __restrict__ d_next_last_token_ids,
                                   int32_t* __restrict__ d_next_sequence_length,
                                   int32_t* __restrict__ d_next_context_lengths) {
    __shared__ float s_warp[kMaxWarpsPerBlock];
    __shared__ float s_total;
    __shared__ int32_t s_chosen;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;
    const int32_t argmax_idx = d_argmax_idx[0];

    int32_t chosen = argmax_idx;
    if (!params.IsGreedy() && probs != nullptr && num_tiles > 0 &&
        num_tiles <= TwoStageSamplingScratch::kMaxBlocks) {
        // Prefix-scan precomputed per-tile masses in place instead of re-scanning all tiles in Stage 2.
        if (tid == 0) {
            double acc = 0.0;
            for (int32_t t = 0; t < num_tiles; ++t) {
                acc += static_cast<double>(tile_cdf_inout[t]);
                tile_cdf_inout[t] = static_cast<float>(acc);
            }
            s_total = static_cast<float>(acc);
            s_chosen = vocab_size;
        }
        __syncthreads();

        if (s_total > 0.0f && s_total == s_total) {
            Philox4x32State rng = Philox4x32::MakeState(params.seed, step_counter, row_idx, 0U);
            const float u = fminf(fmaxf(Philox4x32::Uniform01(rng), 0.0f), 1.0f);
            const float target_u = u * s_total;

            int32_t lo = 0, hi = num_tiles - 1;
            while (lo < hi) {
                const int32_t mid = lo + ((hi - lo) >> 1);
                if (tile_cdf_inout[mid] >= target_u) hi = mid;
                else lo = mid + 1;
            }
            const float prev_cdf = (lo > 0) ? tile_cdf_inout[lo - 1] : 0.0f;
            const float rem_u = fmaxf(0.0f, target_u - prev_cdf);
            const int32_t base = lo * TwoStageSamplingScratch::kTileSpan;
            float running = 0.0f;

            for (int32_t cb = 0; cb < TwoStageSamplingScratch::kTileSpan; cb += kArgMaxBlockThreads) {
                const int32_t col = base + cb + tid;
                const float p = (col < vocab_size && probs[col] > 0.0f && probs[col] == probs[col])
                                    ? probs[col] : 0.0f;
                float winc = p;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float n = __shfl_up_sync(0xFFFFFFFFU, winc, o);
                    if (lane >= o) winc += n;
                }
                if (lane == 31) s_warp[wid] = winc;
                __syncthreads();

                float wbase = 0.0f;
                if (wid == 0) {
                    const float wsum = (lane < kMaxWarpsPerBlock) ? s_warp[lane] : 0.0f;
                    float wscan = wsum;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const float n = __shfl_up_sync(0xFFFFFFFFU, wscan, o);
                        if (lane >= o) wscan += n;
                    }
                    if (lane < kMaxWarpsPerBlock) s_warp[lane] = wscan - wsum;
                    if (lane == kMaxWarpsPerBlock - 1) s_warp[kMaxWarpsPerBlock - 1] = wscan;
                }
                __syncthreads();
                wbase = s_warp[wid];

                const bool hit = (col < vocab_size) && (p > 0.0f) && ((running + wbase + winc) >= rem_u);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFU, hit);
                if (mask != 0U) {
                    const int32_t fl = __ffs(static_cast<int32_t>(mask)) - 1;
                    if (lane == fl) atomicMin(&s_chosen, col);
                }
                __syncthreads();
                running += s_warp[kMaxWarpsPerBlock - 1];
            }
            chosen = (s_chosen < vocab_size) ? s_chosen : argmax_idx;
        }
    }

    if (tid == 0) {
        out_token_ptr[0] = chosen;
        if (prepare_next_step && next_past_kv_len >= 0 && d_next_input_ids != nullptr) {
            d_next_input_ids[0] = chosen;
            d_next_position_ids[0] = next_past_kv_len;
            d_next_last_token_ids[0] = 1;
            d_next_sequence_length[0] = next_total_seq_len;
            d_next_context_lengths[0] = next_ctx_len;
        }
    }
}

} //namespace

CudaError SampleTwoStageMultiBlock(const float* d_logits_row,
                                   int32_t vocab_size,
                                   const SamplingParams& params,
                                   uint64_t step_counter,
                                   int32_t row_idx,
                                   int32_t* out_token_ptr,
                                   float* out_probs,
                                   cudaStream_t stream,
                                   TwoStageSamplingScratch* scratch,
                                   bool prepare_next_step,
                                   int32_t next_past_kv_len,
                                   int32_t next_total_seq_len,
                                   int32_t next_ctx_len,
                                   int32_t* d_next_input_ids,
                                   int32_t* d_next_position_ids,
                                   int32_t* d_next_last_token_ids,
                                   int32_t* d_next_sequence_length,
                                   int32_t* d_next_context_lengths) {
    if (scratch == nullptr || !scratch->initialized) {
        CUDA_GENERAL_ERROR("TwoStageSamplingScratch must be initialized for two-stage sampling");
    }
    if (vocab_size > scratch->probs_capacity && out_probs == nullptr) {
        CUDA_GENERAL_ERROR("Insufficient scratch->probs_capacity and null out_probs");
    }

    // Guarantee probs_ptr points to the caller's out_probs whenever provided so parity tests read final probs.
    float* probs_ptr = (out_probs != nullptr) ? out_probs : scratch->d_probs_fallback.data();
    if (out_probs != nullptr && vocab_size > scratch->probs_capacity) {
        // Caller-supplied out_probs still works even if fallback scratch wasn't sized to vocab_size.
        probs_ptr = out_probs;
    }

    const int32_t num_blocks = TwoStageSamplingScratch::ComputeNumBlocks(vocab_size, kArgMaxBlockThreads);
    if (num_blocks > scratch->active_blocks) {
        CUDA_GENERAL_ERROR("TwoStageSamplingScratch active_blocks smaller than num_blocks");
    }

    const float inv_temp = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 1.0f;
    const float top_p = (params.top_p <= 0.0f || params.top_p > 1.0f) ? 1.0f : params.top_p;

    Stage1MinMaxKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, inv_temp,
        scratch->block_min.data(), scratch->block_max.data(), scratch->block_argmax_idx.data());
    CUDA_CHECK_KERNEL(stream);

    FinalizeMinMaxKernel<<<1, kWarpSize, 0, stream>>>(
        scratch->block_min.data(), scratch->block_max.data(), scratch->block_argmax_idx.data(),
        num_blocks, params.top_k, vocab_size,
        scratch->d_lo.data(), scratch->d_hi.data(), scratch->d_argmax_idx.data(),
        scratch->d_top_k_lo.data(), scratch->d_top_k_hi.data(), scratch->d_top_k_cutoff.data());
    CUDA_CHECK_KERNEL(stream);

    if (params.top_k > 0 && params.top_k < vocab_size) {
        for (int iter = 0; iter < kTopKBinarySearchIters; ++iter) {
            InitTopKMidKernel<<<1, kWarpSize, 0, stream>>>(
                scratch->d_top_k_lo.data(), scratch->d_top_k_hi.data(), scratch->d_top_k_mid.data());
            CUDA_CHECK_KERNEL(stream);
            Stage1CountAboveKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
                d_logits_row, vocab_size, inv_temp, scratch->d_top_k_mid.data(), scratch->block_cnt.data());
            CUDA_CHECK_KERNEL(stream);
            UpdateTopKBoundsKernel<<<1, kWarpSize, 0, stream>>>(
                scratch->block_cnt.data(), num_blocks, params.top_k,
                scratch->d_top_k_lo.data(), scratch->d_top_k_hi.data(),
                scratch->d_top_k_mid.data(), scratch->d_top_k_count.data());
            CUDA_CHECK_KERNEL(stream);
        }
        // Keep top_k cutoff parity between sampling and draft preparation paths.
        FinalizeTopKCutoffKernel<<<1, kWarpSize, 0, stream>>>(
            scratch->d_top_k_lo.data(), scratch->d_top_k_cutoff.data());
        CUDA_CHECK_KERNEL(stream);
    }

    Stage1ExpAndSumKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, inv_temp,
        scratch->d_hi.data(), scratch->d_top_k_cutoff.data(),
        probs_ptr, scratch->block_exp_sum.data());
    CUDA_CHECK_KERNEL(stream);

    ReduceSumAndInvKernel<<<1, kWarpSize, 0, stream>>>(
        scratch->block_exp_sum.data(), num_blocks,
        scratch->d_total_exp.data(), scratch->d_inv_total.data());
    CUDA_CHECK_KERNEL(stream);

    if (top_p < 1.0f) {
        CUDA_TRY(scratch->global_hist.fill(0, stream));
        Stage1TopPHistKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
            probs_ptr, vocab_size, scratch->d_inv_total.data(), scratch->global_hist.data());
        CUDA_CHECK_KERNEL(stream);
        ResolveTopPKernel<<<1, kWarpSize, 0, stream>>>(
            scratch->global_hist.data(), top_p, scratch->d_p_cutoff.data());
        CUDA_CHECK_KERNEL(stream);
    }

    Stage1MaskAndSumKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
        probs_ptr, vocab_size, scratch->d_inv_total.data(), scratch->d_p_cutoff.data(),
        top_p, scratch->d_argmax_idx.data(), scratch->block_exp_sum.data());
    CUDA_CHECK_KERNEL(stream);

    ReduceSumAndInvKernel<<<1, kWarpSize, 0, stream>>>(
        scratch->block_exp_sum.data(), num_blocks,
        scratch->d_kept_sum.data(), scratch->d_inv_kept.data());
    CUDA_CHECK_KERNEL(stream);

    Stage1ScaleKernel<<<num_blocks, kArgMaxBlockThreads, 0, stream>>>(
        probs_ptr, vocab_size, scratch->d_inv_kept.data());
    CUDA_CHECK_KERNEL(stream);

    const int32_t num_tiles = (vocab_size + TwoStageSamplingScratch::kTileSpan - 1) /
                              TwoStageSamplingScratch::kTileSpan;
    // Compute tile sums in parallel across CTAs so Stage2SampleKernel runs only scan + pick.
    if (!params.IsGreedy() && num_tiles > 0 && num_tiles <= TwoStageSamplingScratch::kMaxBlocks) {
        Stage1TileSumsKernel<<<num_tiles, kArgMaxBlockThreads, 0, stream>>>(
            probs_ptr, vocab_size, TwoStageSamplingScratch::kTileSpan, scratch->tile_cdf.data());
        CUDA_CHECK_KERNEL(stream);
    }

    Stage2SampleKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        probs_ptr, vocab_size, scratch->d_argmax_idx.data(), params, step_counter, row_idx,
        out_token_ptr, scratch->tile_cdf.data(), num_tiles,
        prepare_next_step, next_past_kv_len, next_total_seq_len, next_ctx_len,
        d_next_input_ids, d_next_position_ids, d_next_last_token_ids,
        d_next_sequence_length, d_next_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

} // namespace mespdec
