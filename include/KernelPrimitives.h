#pragma once

#include <cstdint>
#include <cfloat>

// Shared device reductions for ArgMax, softmax, and top-p/top-k kernels.

namespace mespdec::kernels {

constexpr int32_t kArgMaxBlockThreads = 512;
constexpr int32_t kWarpSize = 32;
constexpr int32_t kMaxWarpsPerBlock = kArgMaxBlockThreads / kWarpSize;
constexpr int32_t kTopPHistBins = 256;
// Number of binary-search iterations for top-K threshold refinement (trades precision for speed).
constexpr int32_t kTopKBinarySearchIters = 20;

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

// Stateless callable functors for templated warp/block reductions.
struct SumFloatOp {
    __device__ __forceinline__ float operator()(float a, float b) const noexcept { return a + b; }
};

struct MinFloatOp {
    __device__ __forceinline__ float operator()(float a, float b) const noexcept { return fminf(a, b); }
};

struct MaxFloatOp {
    __device__ __forceinline__ float operator()(float a, float b) const noexcept { return fmaxf(a, b); }
};

struct MinMaxArgMaxState {
    float min_val = FLT_MAX;
    float max_val = -FLT_MAX;
    int32_t argmax_idx = 0;
};

struct MinMaxArgMaxOp {
    __device__ __forceinline__ MinMaxArgMaxState operator()(const MinMaxArgMaxState& a,
                                                            const MinMaxArgMaxState& b) const noexcept {
        MinMaxArgMaxState out = a;
        out.min_val = fminf(a.min_val, b.min_val);
        ReduceMaxPair(out.max_val, out.argmax_idx, b.max_val, b.argmax_idx);
        return out;
    }
};

// Templated warp reduction for scalar float values using a callable functor.
template <typename Op>
__device__ __forceinline__ float WarpReduceFloat(float val, Op op = Op{}) {
#pragma unroll
    for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
        val = op(val, __shfl_down_sync(0xFFFFFFFFU, val, offset));
    }
    return val;
}

// Templated block reduction for scalar float values (Sum / Min / Max).
template <typename Op>
__device__ __forceinline__ float BlockReduceFloat(float local_val,
                                                  float* s_warp,
                                                  float identity,
                                                  Op op = Op{}) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    const float wval = WarpReduceFloat(local_val, op);
    if (lane == 0) s_warp[wid] = wval;
    __syncthreads();

    if (wid == 0) {
        float v = (lane < kMaxWarpsPerBlock) ? s_warp[lane] : identity;
        v = WarpReduceFloat(v, op);
        if (lane == 0) s_warp[0] = v;
    }
    __syncthreads();
    const float block_val = s_warp[0];
    __syncthreads();
    return block_val;
}

// Block-level fused Min + Max + lowest-index ArgMax with separate typed index scratch.
__device__ __forceinline__ MinMaxArgMaxState BlockReduceMinMaxArgMax(MinMaxArgMaxState local_st,
                                                                     float* s_min,
                                                                     float* s_max,
                                                                     int32_t* s_idx) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;
    const MinMaxArgMaxOp op{};

#pragma unroll
    for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
        MinMaxArgMaxState other{};
        other.min_val = __shfl_down_sync(0xFFFFFFFFU, local_st.min_val, offset);
        other.max_val = __shfl_down_sync(0xFFFFFFFFU, local_st.max_val, offset);
        other.argmax_idx = __shfl_down_sync(0xFFFFFFFFU, local_st.argmax_idx, offset);
        local_st = op(local_st, other);
    }

    if (lane == 0) {
        s_min[wid] = local_st.min_val;
        s_max[wid] = local_st.max_val;
        s_idx[wid] = local_st.argmax_idx;
    }
    __syncthreads();

    if (wid == 0) {
        MinMaxArgMaxState acc{};
        acc.min_val = (lane < kMaxWarpsPerBlock) ? s_min[lane] : FLT_MAX;
        acc.max_val = (lane < kMaxWarpsPerBlock) ? s_max[lane] : -FLT_MAX;
        acc.argmax_idx = (lane < kMaxWarpsPerBlock) ? s_idx[lane] : 0;
#pragma unroll
        for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
            MinMaxArgMaxState other{};
            other.min_val = __shfl_down_sync(0xFFFFFFFFU, acc.min_val, offset);
            other.max_val = __shfl_down_sync(0xFFFFFFFFU, acc.max_val, offset);
            other.argmax_idx = __shfl_down_sync(0xFFFFFFFFU, acc.argmax_idx, offset);
            acc = op(acc, other);
        }
        if (lane == 0) {
            s_min[0] = acc.min_val;
            s_max[0] = acc.max_val;
            s_idx[0] = acc.argmax_idx;
        }
    }
    __syncthreads();
    MinMaxArgMaxState out{s_min[0], s_max[0], s_idx[0]};
    __syncthreads();
    return out;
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
    for (int iter = 0; iter < kTopKBinarySearchIters; ++iter) {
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
    // Load 16-byte aligned logit packs before handling the scalar tail (151665 % 4 == 1).
    const int32_t vec_limit = vocab_size / 4;
    const float4* logits_vec = reinterpret_cast<const float4*>(d_logits_row);
    for (int32_t v = tid; v < vec_limit; v += kArgMaxBlockThreads) {
        const float4 pack = logits_vec[v];
        const int32_t base = v * 4;
        const float vals[4] = {pack.x, pack.y, pack.z, pack.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v_scaled = isfinite(vals[k]) ? (vals[k] * inv_temp) : -FLT_MAX;
            if (v_scaled < top_k_cutoff) v_scaled = -FLT_MAX;
            ReduceMaxPair(local_max, local_idx, v_scaled, base + k);
        }
    }
    for (int32_t col = vec_limit * 4 + tid; col < vocab_size; col += kArgMaxBlockThreads) {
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

// Parallel inverse-CDF sampler:
// - Fast path (0 < vocab_size <= kArgMaxBlockThreads): single-block warp/shared inclusive scan.
// - Tiled path (vocab_size > kArgMaxBlockThreads): iterative, non-recursive tile scan.
__device__ __forceinline__ int32_t SampleInverseCdfParallelDevice(
    const float* __restrict__ p_row,
    const float* __restrict__ q_row,
    bool use_residual,
    bool is_ngram_draft,
    int32_t rejected_tok,
    int32_t vocab_size,
    float u,
    int32_t fallback_idx,
    float* s_warp_sum,
    float* s_tile_cdf,
    int32_t* dbg_used_fallback = nullptr) {
    constexpr int32_t kTileSize = 1024;
    constexpr int32_t kMaxTiles = 256;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    // Double tile width to halve Pass-1 tile iterations and __syncthreads() barriers on 151k vocabs.
    constexpr int32_t kEffectiveTileSize = kTileSize * 2;
    const int32_t lane = tid & (kWarpSize - 1);
    const int32_t wid = tid >> 5;

    const float clamped_u = fminf(fmaxf(u, 0.0f), 1.0f);

    auto weight_at = [&](int32_t col, bool active_res) -> float {
        if (col < 0 || col >= vocab_size) return 0.0f;
        float w = p_row[col];
        if (active_res) {
            w = is_ngram_draft ? ((col == rejected_tok) ? 0.0f : w)
                               : fmaxf(0.0f, w - q_row[col]);
        }
        return (isfinite(w) && w > 0.0f) ? w : 0.0f;
    };

    if (vocab_size <= 0) {
        if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
        return fallback_idx;
    }

    __shared__ float s_total_mass;
    __shared__ bool s_use_residual_eff;
    __shared__ int32_t s_chosen_col;
    __shared__ int32_t s_last_pos_col;

    if (tid == 0) {
        s_use_residual_eff = use_residual;
    }
    __syncthreads();

    // --- Single-block fast path for vocab_size <= kArgMaxBlockThreads (512) ---
    if (vocab_size <= kArgMaxBlockThreads) {
        for (int pass = 0; pass < 2; ++pass) {
            const bool active_res = s_use_residual_eff;
            const bool valid = (tid < vocab_size);
            const float w = valid ? weight_at(tid, active_res) : 0.0f;

            if (tid == 0) {
                s_chosen_col = vocab_size;
                s_last_pos_col = -1;
                s_total_mass = 0.0f;
            }
            __syncthreads();

            // Publish the last positive-weight lane in this block.
            int32_t lane_pos = (valid && (w > 0.0f)) ? tid : -1;
#pragma unroll
            for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
                const int32_t other = __shfl_down_sync(0xFFFFFFFFU, lane_pos, offset);
                if (other > lane_pos) lane_pos = other;
            }
            if (lane == 0 && lane_pos >= 0) atomicMax(&s_last_pos_col, lane_pos);

            // 1. Intra-warp inclusive scan (float shuffles to avoid double-shuffle mismatch).
            float warp_inc = w;
#pragma unroll
            for (int offset = 1; offset < kWarpSize; offset <<= 1) {
                const float n = __shfl_up_sync(0xFFFFFFFFU, warp_inc, offset);
                if (lane >= offset) warp_inc += n;
            }
            if (lane == kWarpSize - 1) {
                s_warp_sum[wid] = warp_inc;
            }
            __syncthreads();

            // 2. Exclusive warp offsets + total block mass in warp 0.
            float warp_base = 0.0f;
            if (wid == 0) {
                const float wsum = (lane < kMaxWarpsPerBlock) ? s_warp_sum[lane] : 0.0f;
                float winc = wsum;
#pragma unroll
                for (int offset = 1; offset < kWarpSize; offset <<= 1) {
                    const float n = __shfl_up_sync(0xFFFFFFFFU, winc, offset);
                    if (lane >= offset) winc += n;
                }
                if (lane < kMaxWarpsPerBlock) {
                    s_warp_sum[lane] = winc - wsum;
                }
                if (lane == kMaxWarpsPerBlock - 1) {
                    s_total_mass = winc;
                }
            }
            __syncthreads();
            warp_base = s_warp_sum[wid];

            const float total_mass = s_total_mass;
            if (active_res && (!(total_mass > 1e-7f) || !isfinite(total_mass))) {
                if (pass == 0) {
                    if (tid == 0) s_use_residual_eff = false;
                    __syncthreads();
                    continue;
                }
                if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
                return fallback_idx;
            }
            if (!(total_mass > 0.0f) || !isfinite(total_mass)) {
                if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
                return fallback_idx;
            }

            // 3. Ballot first lane whose inclusive CDF >= target_u.
            const float target_u = clamped_u * total_mass;
            const float item_cdf = warp_base + warp_inc;
            const bool hit = valid && (w > 0.0f) && (item_cdf >= target_u);
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFU, hit);
            if (hit_mask != 0U) {
                const int32_t first_lane = __ffs(static_cast<int32_t>(hit_mask)) - 1;
                if (lane == first_lane) {
                    atomicMin(&s_chosen_col, tid);
                }
            }
            // Capture the last positive lane's CDF via shared staging with a barrier.
            __syncthreads();

            if (s_chosen_col < vocab_size) {
                return s_chosen_col;
            }
            if (s_last_pos_col >= 0) {
                return s_last_pos_col;
            }
            if (!active_res) {
                break;
            }
            if (tid == 0) s_use_residual_eff = false;
            __syncthreads();
        }

        if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
        return fallback_idx;
    }

    // --- Tiled path for vocab_size > kArgMaxBlockThreads ---
    const int32_t num_tiles = (vocab_size + kEffectiveTileSize - 1) / kEffectiveTileSize;
    if (num_tiles > kMaxTiles) {
        if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
        return fallback_idx;
    }

    __shared__ float s_tile_exc[kMaxTiles];
    __shared__ int32_t s_chosen_tile;
    __shared__ float s_tile_target_u;
    __shared__ float s_chunk_total;

    for (int pass = 0; pass < 2; ++pass) {
        const bool active_res = s_use_residual_eff;
        if (tid == 0) {
            s_chosen_tile = -1;
            s_tile_target_u = 0.0f;
            s_chosen_col = vocab_size;
            s_last_pos_col = -1;
        }
        __syncthreads();

        // Pass 1: Parallel tile mass sums.
        for (int32_t tile = 0; tile < num_tiles; ++tile) {
            const int32_t base = tile * kEffectiveTileSize;
            float local_sum = 0.0f;
            for (int32_t off = tid; off < kEffectiveTileSize && (base + off) < vocab_size; off += kArgMaxBlockThreads) {
                local_sum += weight_at(base + off, active_res);
            }
            local_sum = WarpReduceSum(local_sum);
            if (lane == 0) s_warp_sum[wid] = local_sum;
            __syncthreads();
            if (wid == 0) {
                float sum = (lane < kMaxWarpsPerBlock) ? s_warp_sum[lane] : 0.0f;
                sum = WarpReduceSum(sum);
                if (lane == 0) s_tile_cdf[tile] = sum;
            }
            __syncthreads();
        }

        // Pass 2: Exclusive & inclusive prefix scan across tiles.
        if (tid == 0) {
            double acc = 0.0;
            for (int32_t tile = 0; tile < num_tiles; ++tile) {
                const double mass = static_cast<double>(s_tile_cdf[tile]);
                s_tile_exc[tile] = static_cast<float>(acc);
                acc += mass;
                s_tile_cdf[tile] = static_cast<float>(acc);
            }
            s_total_mass = static_cast<float>(acc);
        }
        __syncthreads();

        if (active_res && (!(s_total_mass > 1e-7f) || !isfinite(s_total_mass))) {
            if (pass == 0) {
                if (tid == 0) s_use_residual_eff = false;
                __syncthreads();
                continue;
            }
            if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
            return fallback_idx;
        }
        if (!(s_total_mass > 0.0f) || !isfinite(s_total_mass)) {
            if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
            return fallback_idx;
        }

        // Pass 3: Select first tile with positive mass covering target_u.
        if (tid == 0) {
            const float target_u = fminf(clamped_u * s_total_mass, nextafterf(s_total_mass, 0.0f));
            int32_t picked = -1;
            for (int32_t tile = 0; tile < num_tiles; ++tile) {
                const float exc = s_tile_exc[tile];
                const float inc = s_tile_cdf[tile];
                if (inc > exc && target_u <= inc) {
                    picked = tile;
                    s_tile_target_u = fmaxf(0.0f, target_u - exc);
                    break;
                }
            }
            s_chosen_tile = picked;
        }
        __syncthreads();

        if (s_chosen_tile < 0) {
            if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
            return fallback_idx;
        }

        // Pass 4: Parallel intra-tile scan across all chunks (uniform barriers, no early break).
        const int32_t tile_base = s_chosen_tile * kEffectiveTileSize;
        const float tile_target_u = s_tile_target_u;
        float running_prefix = 0.0f;

        for (int32_t chunk_base = 0; chunk_base < kEffectiveTileSize; chunk_base += kArgMaxBlockThreads) {
            const int32_t col = tile_base + chunk_base + tid;
            const bool valid = (col < vocab_size);
            const float w = valid ? weight_at(col, active_res) : 0.0f;

            // Publish the last positive-weight column in this chunk.
            int32_t lane_pos = (valid && (w > 0.0f)) ? col : -1;
#pragma unroll
            for (int offset = kWarpSize / 2; offset >= 1; offset >>= 1) {
                const int32_t other = __shfl_down_sync(0xFFFFFFFFU, lane_pos, offset);
                if (other > lane_pos) lane_pos = other;
            }
            if (lane == 0 && lane_pos >= 0) atomicMax(&s_last_pos_col, lane_pos);

            // Intra-warp inclusive scan.
            float warp_inc = w;
#pragma unroll
            for (int offset = 1; offset < kWarpSize; offset <<= 1) {
                const float n = __shfl_up_sync(0xFFFFFFFFU, warp_inc, offset);
                if (lane >= offset) warp_inc += n;
            }
            if (lane == kWarpSize - 1) s_warp_sum[wid] = warp_inc;
            __syncthreads();

            // Exclusive warp offsets + chunk total in warp 0.
            float warp_base = 0.0f;
            float block_sum = 0.0f;
            if (wid == 0) {
                const float wsum = (lane < kMaxWarpsPerBlock) ? s_warp_sum[lane] : 0.0f;
                float winc = wsum;
#pragma unroll
                for (int offset = 1; offset < kWarpSize; offset <<= 1) {
                    const float n = __shfl_up_sync(0xFFFFFFFFU, winc, offset);
                    if (lane >= offset) winc += n;
                }
                if (lane < kMaxWarpsPerBlock) {
                    s_warp_sum[lane] = winc - wsum;
                }
                if (lane == kMaxWarpsPerBlock - 1) {
                    s_chunk_total = winc;
                }
            }
            __syncthreads();
            warp_base = s_warp_sum[wid];
            block_sum = s_chunk_total;

            const float item_cdf = running_prefix + warp_base + warp_inc;
            const bool hit = valid && (w > 0.0f) && (item_cdf >= tile_target_u);
            const uint32_t hit_mask = __ballot_sync(0xFFFFFFFFU, hit);
            if (hit_mask != 0U) {
                const int32_t first_lane = __ffs(static_cast<int32_t>(hit_mask)) - 1;
                if (lane == first_lane) {
                    atomicMin(&s_chosen_col, col);
                }
            }
            __syncthreads();

            running_prefix += block_sum;
        }

        if (s_chosen_col < vocab_size) {
            return s_chosen_col;
        }
        if (s_last_pos_col >= 0) {
            return s_last_pos_col;
        }
        if (!active_res) {
            break;
        }
        if (tid == 0) s_use_residual_eff = false;
        __syncthreads();
    }

    if (tid == 0 && dbg_used_fallback) atomicAdd(dbg_used_fallback, 1);
    return fallback_idx;
}

} // namespace mespdec::kernels
