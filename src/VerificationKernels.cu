#include "VerificationKernels.h"

#include <cfloat>

using namespace cuda;

namespace mespdec {

namespace {

constexpr int32_t kArgMaxBlockThreads = 512;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kMaxWarpsPerBlock = kArgMaxBlockThreads / kWarpSize;

// Deterministic tie-breaking: prefer strictly larger logit, or smaller token index on exact tie
// (matches std::max_element behavior bit-for-bit)
__device__ __forceinline__ void ReduceMaxPair(float& best_val, int32_t& best_idx,
                                              float cand_val, int32_t cand_idx) {
    if (cand_val > best_val || (cand_val == best_val && cand_idx < best_idx)) {
        best_val = cand_val;
        best_idx = cand_idx;
    }
}

__device__ __forceinline__ void WarpReduceArgMax(float& val, int32_t& idx) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
        float other_val = __shfl_down_sync(0xFFFFFFFF, val, offset);
        int32_t other_idx = __shfl_down_sync(0xFFFFFFFF, idx, offset);
        ReduceMaxPair(val, idx, other_val, other_idx);
    }
}

__device__ __forceinline__ float WarpReduceSum(float val) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFF, val, offset);
    }
    return val;
}

constexpr int32_t kTopPHistBins = 256;

// Computes the exact top-K cutoff logit (or -FLT_MAX if top_k <= 0 or >= vocab_size)
// using iterative threshold/count refinement over active logits [0 .. vocab_size - 1].
// Avoids O(V log V) sorting and keeps VRAM footprint at O(1).
__device__ float FindTopKThreshold(const float* __restrict__ d_logits_row,
                                   int32_t vocab_size,
                                   float inv_temp,
                                   int32_t top_k,
                                   float* s_reduce) {
    if (top_k <= 0 || top_k >= vocab_size) {
        return -FLT_MAX;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    // Find [lo, hi] range of finite scaled logits
    float local_min = FLT_MAX;
    float local_max = -FLT_MAX;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        const float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
        local_min = fminf(local_min, v);
        local_max = fmaxf(local_max, v);
    }

    // Block min/max via warp shuffles + s_reduce
    for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
        local_min = fminf(local_min, __shfl_down_sync(0xFFFFFFFF, local_min, offset));
        local_max = fmaxf(local_max, __shfl_down_sync(0xFFFFFFFF, local_max, offset));
    }
    __shared__ float s_min[kMaxWarpsPerBlock];
    __shared__ float s_max[kMaxWarpsPerBlock];
    if (lane == 0) {
        s_min[wid] = local_min;
        s_max[wid] = local_max;
    }
    __syncthreads();
    if (wid == 0) {
        float mn = (lane < kMaxWarpsPerBlock) ? s_min[lane] : FLT_MAX;
        float mx = (lane < kMaxWarpsPerBlock) ? s_max[lane] : -FLT_MAX;
        for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
            mn = fminf(mn, __shfl_down_sync(0xFFFFFFFF, mn, offset));
            mx = fmaxf(mx, __shfl_down_sync(0xFFFFFFFF, mx, offset));
        }
        if (lane == 0) {
            s_min[0] = mn;
            s_max[0] = mx;
        }
    }
    __syncthreads();

    float lo = s_min[0];
    float hi = s_max[0];
    __shared__ int32_t s_count;

    // 20 binary-search iterations narrow threshold to ~1e-6 relative precision
    for (int iter = 0; iter < 20; ++iter) {
        const float mid = 0.5f * (lo + hi);
        int32_t cnt = 0;
        for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
            const float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
            if (v >= mid) {
                ++cnt;
            }
        }
        // Warp + block sum of cnt
        for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
            cnt += __shfl_down_sync(0xFFFFFFFF, cnt, offset);
        }
        __shared__ int32_t s_warp_cnt[kMaxWarpsPerBlock];
        if (lane == 0) s_warp_cnt[wid] = cnt;
        __syncthreads();
        if (wid == 0) {
            int32_t total = (lane < kMaxWarpsPerBlock) ? s_warp_cnt[lane] : 0;
            for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
                total += __shfl_down_sync(0xFFFFFFFF, total, offset);
            }
            if (lane == 0) s_count = total;
        }
        __syncthreads();

        if (s_count >= top_k) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (void)s_reduce;
    return lo;
}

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

// Single-CTA kernel that populates all 5 device input tensors from constant memory
__global__ void PrepareForwardTensorsKernel(ForwardInputPack pack,
                                            int32_t* __restrict__ d_input_ids,
                                            int32_t* __restrict__ d_position_ids,
                                            int32_t* __restrict__ d_last_token_ids,
                                            int32_t* __restrict__ d_sequence_length,
                                            int32_t* __restrict__ d_context_lengths) {
    int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (tid < pack.num_tokens) {
        d_input_ids[tid] = pack.tokens[tid];
        d_position_ids[tid] = pack.past_kv_len + tid;
    }

    if (tid < pack.num_logits_to_gather) {
        if (pack.num_logits_to_gather == 1) {
            d_last_token_ids[0] = pack.num_tokens;
        } else {
            int32_t start_idx = pack.num_tokens - pack.num_logits_to_gather;
            d_last_token_ids[tid] = start_idx + tid + 1;
        }
    }

    if (tid == 0) {
        d_sequence_length[0] = pack.total_seq_len;
        d_context_lengths[0] = pack.ctx_len;
    }
}

// Device-to-device preparation kernel for 1-token Draft steps (d = 1 .. K-1)
// and Target Verification step (reads draft proposals directly from GPU/ZeroCopy memory).
__global__ void PrepareDraftForwardFromDeviceKernel(const int32_t* __restrict__ d_token_ptr,
                                                    int32_t past_kv_len,
                                                    int32_t total_seq_len,
                                                    int32_t ctx_len,
                                                    int32_t* __restrict__ d_input_ids,
                                                    int32_t* __restrict__ d_position_ids,
                                                    int32_t* __restrict__ d_last_token_ids,
                                                    int32_t* __restrict__ d_sequence_length,
                                                    int32_t* __restrict__ d_context_lengths) {
    if (threadIdx.x == 0) {
        d_input_ids[0] = *d_token_ptr;
        d_position_ids[0] = past_kv_len;
        d_last_token_ids[0] = 1;
        d_sequence_length[0] = total_seq_len;
        d_context_lengths[0] = ctx_len;
    }
}

__global__ void PrepareTargetVerificationFromDeviceKernel(int32_t bonus_token,
                                                          const int32_t* __restrict__ d_draft_proposals,
                                                          int32_t cur_k,
                                                          int32_t past_kv_len,
                                                          int32_t total_seq_len,
                                                          int32_t ctx_len,
                                                          int32_t* __restrict__ d_input_ids,
                                                          int32_t* __restrict__ d_position_ids,
                                                          int32_t* __restrict__ d_last_token_ids,
                                                          int32_t* __restrict__ d_sequence_length,
                                                          int32_t* __restrict__ d_context_lengths) {
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t num_tokens = cur_k + 1;

    if (tid < num_tokens) {
        d_input_ids[tid] = (tid == 0) ? bonus_token : d_draft_proposals[tid - 1];
        d_position_ids[tid] = past_kv_len + tid;
        d_last_token_ids[tid] = tid + 1;
    }

    if (tid == 0) {
        d_sequence_length[0] = total_seq_len;
        d_context_lengths[0] = ctx_len;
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

// Pure-GPU initializer for d_kv_cache_block_offsets (avoids host-to-device copy from HostStagingBlock)
__global__ void InitKvCacheBlockOffsetsKernel(int32_t* __restrict__ d_offsets,
                                              int32_t active_blocks,
                                              int32_t max_blocks_per_seq,
                                              int32_t num_layers) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b < active_blocks) {
        d_offsets[b] = 2 * b * num_layers;
        d_offsets[max_blocks_per_seq + b] = 2 * b * num_layers + 1;
    }
}


} // namespace

CudaError PrepareForwardTensors(const ForwardInputPack& pack,
                                int32_t* d_input_ids,
                                int32_t* d_position_ids,
                                int32_t* d_last_token_ids,
                                int32_t* d_sequence_length,
                                int32_t* d_context_lengths,
                                cudaStream_t stream) {
    PrepareForwardTensorsKernel<<<1, kWarpSize, 0, stream>>>(
        pack, d_input_ids, d_position_ids, d_last_token_ids,
        d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

// Host launchers for device-to-device Draft and Target input tensor preparation
CudaError PrepareDraftForwardFromDevice(const int32_t* d_token_ptr,
                                        int32_t past_kv_len,
                                        int32_t total_seq_len,
                                        int32_t ctx_len,
                                        int32_t* d_input_ids,
                                        int32_t* d_position_ids,
                                        int32_t* d_last_token_ids,
                                        int32_t* d_sequence_length,
                                        int32_t* d_context_lengths,
                                        cudaStream_t stream) {
    PrepareDraftForwardFromDeviceKernel<<<1, 1, 0, stream>>>(
        d_token_ptr, past_kv_len, total_seq_len, ctx_len,
        d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError PrepareTargetVerificationFromDevice(int32_t bonus_token,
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
                                              cudaStream_t stream) {
    PrepareTargetVerificationFromDeviceKernel<<<1, kWarpSize, 0, stream>>>(
        bonus_token, d_draft_proposals, cur_k, past_kv_len, total_seq_len, ctx_len,
        d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError ArgMaxSingleRow(const float* d_logits_row,
                          int32_t vocab_size,
                          int32_t* out_token_ptr,
                          cudaStream_t stream) {
    ArgMaxRowsKernel<<<1, kArgMaxBlockThreads, 0, stream>>>(
        d_logits_row, vocab_size, vocab_size, out_token_ptr);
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
    ArgMaxRowsKernel<<<num_rows, kArgMaxBlockThreads, 0, stream>>>(
        d_target_logits, vocab_size, vocab_size_padded, d_target_choices_scratch);
    CUDA_CHECK_KERNEL(stream);

    // Warp-ballot comparison against the K draft proposals
    VerifyDraftTokensKernel<<<1, kWarpSize, 0, stream>>>(
        d_draft_proposals, cur_k, d_target_choices_scratch, out_verify_result);
    CUDA_CHECK_KERNEL(stream);

    return CudaError();
}

// Host launcher for InitKvCacheBlockOffsetsKernel on the single source-of-truth stream
CudaError InitKvCacheBlockOffsets(int32_t* d_offsets,
                                  int32_t active_blocks,
                                  int32_t max_blocks_per_seq,
                                  int32_t num_layers,
                                  cudaStream_t stream) {
    if (d_offsets == nullptr || active_blocks < 0 || max_blocks_per_seq <= 0 ||
        active_blocks > max_blocks_per_seq || num_layers <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in InitKvCacheBlockOffsets");
    }
    if (active_blocks == 0) {
        return CudaError();
    }
    KernelGrid grid(static_cast<unsigned int>(active_blocks), 128);
    InitKvCacheBlockOffsetsKernel<<<grid.gsize(), grid.bsize(), 0, stream>>>(
        d_offsets, active_blocks, max_blocks_per_seq, num_layers);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

} // namespace mespdec
