#pragma once

#include <cstdint>
#include <cfloat>

// Shared device reductions for ArgMax, softmax, and top-p/top-k kernels.

namespace mespdec::kernels {

constexpr int32_t kArgMaxBlockThreads = 512;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kMaxWarpsPerBlock = kArgMaxBlockThreads / kWarpSize;
constexpr int32_t kTopPHistBins = 256;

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

// Shared device top-K threshold helper used by both SamplingKernels and SpeculativeVerifyKernels.
// Computes the exact top-K cutoff logit (or -FLT_MAX if top_k <= 0 or >= vocab_size)
// using iterative threshold/count refinement over active logits [0 .. vocab_size - 1].
// Avoids O(V log V) sorting and keeps VRAM footprint at O(1).
__device__ __forceinline__ float FindTopKThreshold(const float* __restrict__ d_logits_row,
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

// Shared device-side helper used by both SamplingKernels and SpeculativeVerifyKernels
// Computes filtered probabilities p[0..vocab_size-1] (sum ~ 1)
// and returns argmax_idx. Uses the same top_k -> softmax -> 256-bin top_p -> renorm contract.
__device__ __forceinline__ int32_t ComputeFilteredProbsDevice(const float* __restrict__ d_logits_row,
                                                              int32_t vocab_size,
                                                              const SamplingParams& params,
                                                              float* __restrict__ out_probs,
                                                              float* s_reduce,
                                                              int32_t* s_idx_reduce,
                                                              uint32_t* s_hist) {
    __shared__ float s_scalar;
    __shared__ int32_t s_argmax_idx;
    __shared__ float s_p_cutoff;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    const float inv_temp = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 1.0f;
    const float top_p = (params.top_p <= 0.0f || params.top_p > 1.0f) ? 1.0f : params.top_p;
    const float top_k_cutoff = FindTopKThreshold(d_logits_row, vocab_size, inv_temp, params.top_k, s_reduce);

    // 1. Max & argmax over top_k-filtered logits
    float local_max = -FLT_MAX;
    int32_t local_idx = 0;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
        if (v < top_k_cutoff) v = -FLT_MAX;
        ReduceMaxPair(local_max, local_idx, v, col);
    }
    WarpReduceArgMax(local_max, local_idx);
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

    // 2. Unnormalized exp sum
    float local_sum = 0.0f;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float v = isfinite(d_logits_row[col]) ? (d_logits_row[col] * inv_temp) : -FLT_MAX;
        float e = (v < top_k_cutoff || !isfinite(max_scaled)) ? 0.0f : expf(v - max_scaled);
        local_sum += e;
        out_probs[col] = e;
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

    // 3. Optional 256-bin top_p histogram cutoff
    float p_cutoff = 0.0f;
    if (top_p < 1.0f && total_exp > 0.0f && isfinite(total_exp)) {
        for (int32_t b = tid; b < kTopPHistBins; b += kArgMaxBlockThreads) s_hist[b] = 0U;
        __syncthreads();

        const float inv_total = 1.0f / total_exp;
        for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
            float p = out_probs[col] * inv_total;
            int32_t bin = static_cast<int32_t>(p * static_cast<float>(kTopPHistBins - 1));
            bin = max(0, min(kTopPHistBins - 1, bin));
            atomicAdd(&s_hist[bin], 1U);
        }
        __syncthreads();

        if (tid == 0) {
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

    // 4. Mask & renormalize
    const float inv_total = (total_exp > 0.0f && isfinite(total_exp)) ? (1.0f / total_exp) : 0.0f;
    float kept_sum = 0.0f;
    for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
        float p = (inv_total > 0.0f) ? (out_probs[col] * inv_total) : 0.0f;
        if (top_p < 1.0f && p < p_cutoff && col != argmax_idx) {
            p = 0.0f;
        }
        out_probs[col] = p;
        kept_sum += p;
    }
    kept_sum = WarpReduceSum(kept_sum);
    if (lane == 0) s_reduce[wid] = kept_sum;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < kMaxWarpsPerBlock) ? s_reduce[lane] : 0.0f;
        sum = WarpReduceSum(sum);
        if (lane == 0) s_scalar = (sum > 0.0f && isfinite(sum)) ? (1.0f / sum) : 0.0f;
    }
    __syncthreads();
    const float inv_kept = s_scalar;

    if (inv_kept > 0.0f) {
        for (int32_t col = tid; col < vocab_size; col += kArgMaxBlockThreads) {
            out_probs[col] *= inv_kept;
        }
    } else if (tid == 0) {
        out_probs[argmax_idx] = 1.0f;
    }
    __syncthreads();
    return argmax_idx;
}

} // namespace mespdec::kernels
