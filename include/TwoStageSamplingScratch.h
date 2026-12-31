#pragma once

#include <cstdint>
#include "helpers.h"
#include "Block.h"

namespace mespdec {

// Shared device-side two-stage scratch for zero-DtoH, zero-sync sampling across kernels.
struct TwoStageSamplingScratch {
    static constexpr int32_t kMaxBlocks = 128;
    static constexpr int32_t kHistBins  = 256;
    static constexpr int32_t kTileSpan  = 2048;
    static constexpr int32_t kBlockThreads = 512;

    cuda::Block<float>    block_min;
    cuda::Block<float>    block_max;
    cuda::Block<int32_t>  block_argmax_idx;
    cuda::Block<int32_t>  block_cnt;
    cuda::Block<float>    block_exp_sum;
    cuda::Block<uint32_t> global_hist;
    cuda::Block<float>    tile_cdf;
    cuda::Block<float>    d_probs_fallback;

    cuda::Block<float>    d_lo;
    cuda::Block<float>    d_hi;
    cuda::Block<int32_t>  d_argmax_idx;
    cuda::Block<float>    d_top_k_lo;
    cuda::Block<float>    d_top_k_hi;
    cuda::Block<float>    d_top_k_mid;
    cuda::Block<float>    d_top_k_cutoff;
    cuda::Block<int32_t>  d_top_k_count;
    cuda::Block<float>    d_total_exp;
    cuda::Block<float>    d_inv_total;
    cuda::Block<float>    d_p_cutoff;
    cuda::Block<float>    d_kept_sum;
    cuda::Block<float>    d_inv_kept;

    int32_t active_blocks = 0;
    int32_t probs_capacity = 0;
    bool initialized = false;

    cuda::CudaError Initialize(int32_t max_blocks, int32_t max_vocab, cudaStream_t stream) {
        if (max_blocks <= 0 || max_blocks > kMaxBlocks || max_vocab <= 0) {
            CUDA_GENERAL_ERROR("Invalid dimensions in TwoStageSamplingScratch::Initialize");
        }
        const size_t n = static_cast<size_t>(max_blocks);
        CUDA_TRY(block_min.resize(n, stream));
        CUDA_TRY(block_max.resize(n, stream));
        CUDA_TRY(block_argmax_idx.resize(n, stream));
        CUDA_TRY(block_cnt.resize(n, stream));
        CUDA_TRY(block_exp_sum.resize(n, stream));
        CUDA_TRY(global_hist.resize(static_cast<size_t>(kHistBins), stream));
        // Size tile_cdf for the full vocabulary tile count (151665 / 2048 = 75 <= 128) before zeroing.
        const size_t max_tiles = static_cast<size_t>(
            (max_vocab + kTileSpan - 1) / kTileSpan);
        CUDA_TRY(tile_cdf.resize(std::max(n, max_tiles), stream));
        CUDA_TRY(d_probs_fallback.resize(static_cast<size_t>(max_vocab), stream));

        CUDA_TRY(d_lo.resize(1, stream));
        CUDA_TRY(d_hi.resize(1, stream));
        CUDA_TRY(d_argmax_idx.resize(1, stream));
        CUDA_TRY(d_top_k_lo.resize(1, stream));
        CUDA_TRY(d_top_k_hi.resize(1, stream));
        CUDA_TRY(d_top_k_mid.resize(1, stream));
        CUDA_TRY(d_top_k_cutoff.resize(1, stream));
        CUDA_TRY(d_top_k_count.resize(1, stream));
        CUDA_TRY(d_total_exp.resize(1, stream));
        CUDA_TRY(d_inv_total.resize(1, stream));
        CUDA_TRY(d_p_cutoff.resize(1, stream));
        CUDA_TRY(d_kept_sum.resize(1, stream));
        CUDA_TRY(d_inv_kept.resize(1, stream));

        active_blocks = max_blocks;
        probs_capacity = max_vocab;
        initialized = true;
        return cuda::CudaError();
    }

    static int32_t ComputeNumBlocks(int32_t vocab_size, int32_t block_threads = kBlockThreads) noexcept {
        const int32_t span = block_threads * 4;
        const int32_t raw = (vocab_size + span - 1) / span;
        return (raw < 1) ? 1 : ((raw > kMaxBlocks) ? kMaxBlocks : raw);
    }
};

} // namespace mespdec
