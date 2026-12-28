#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "Block.h"
#include "TensorPrepKernels.h"
#include "helpers.h"
#include "macros.h"
#include <cmath>
//#include "StochasticHarness.h"

namespace mespdec {

class TensorPrepKernelsTest : public ::testing::Test {
protected:
    std::unique_ptr<cuda::CudaStream> stream_;

    void SetUp() override {
        cudaGetLastError();
        ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream_, cudaStreamNonBlocking));
    }

    void TearDown() override {
        cudaGetLastError();
    }
};

// ============================================================================
// 1. Input Tensor Preparation Kernel Tests
// ============================================================================

TEST_F(TensorPrepKernelsTest, PrepareForwardTensors_PopulatesAllFiveDeviceTensors) {
    ForwardInputPack pack{};
    pack.num_tokens = 4;
    pack.past_kv_len = 33;
    pack.num_logits_to_gather = 4;
    pack.total_seq_len = 37;
    pack.ctx_len = 4;
    pack.tokens[0] = 101;
    pack.tokens[1] = 102;
    pack.tokens[2] = 103;
    pack.tokens[3] = 104;

    cuda::Block<int32_t> d_input_ids, d_pos_ids, d_last_ids, d_seq_len, d_ctx_len;
    ASSERT_CUDA_SUCCESS(d_input_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_last_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq_len.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx_len.resize_fill(1, 0, *stream_));

    ASSERT_CUDA_SUCCESS(PrepareForwardTensors(
        pack, d_input_ids.data(), d_pos_ids.data(),
        d_last_ids.data(), d_seq_len.data(), d_ctx_len.data(), *stream_));

    std::vector<int32_t> h_in, h_pos, h_last, h_seq, h_ctx;
    ASSERT_CUDA_SUCCESS(d_input_ids.to_vector(h_in, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos_ids.to_vector(h_pos, *stream_));
    ASSERT_CUDA_SUCCESS(d_last_ids.to_vector(h_last, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq_len.to_vector(h_seq, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx_len.to_vector(h_ctx, *stream_));

    EXPECT_EQ(h_in, (std::vector<int32_t>{101, 102, 103, 104}));
    EXPECT_EQ(h_pos, (std::vector<int32_t>{33, 34, 35, 36}));
    EXPECT_EQ(h_last, (std::vector<int32_t>{1, 2, 3, 4}));
    EXPECT_EQ(h_seq[0], 37);
    EXPECT_EQ(h_ctx[0], 4);
}

TEST_F(TensorPrepKernelsTest, PrepareDraftAndTargetFromDevice_ZeroSyncChaining) {
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_proposals;
    ASSERT_CUDA_SUCCESS(z_proposals.resize(3, *stream_));
    z_proposals[0] = 501;
    z_proposals[1] = 502;
    z_proposals[2] = 503;

    cuda::Block<int32_t> d_input_ids, d_pos_ids, d_last_ids, d_seq_len, d_ctx_len;
    ASSERT_CUDA_SUCCESS(d_input_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_last_ids.resize_fill(4, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq_len.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx_len.resize_fill(1, 0, *stream_));

    // 1. Test 1-token Draft chaining directly from device/ZeroCopy pointer
    ASSERT_CUDA_SUCCESS(PrepareDraftForwardFromDevice(
        &z_proposals.data()[1], /*past_kv_len=*/40, /*total_seq_len=*/41, /*ctx_len=*/33,
        d_input_ids.data(), d_pos_ids.data(), d_last_ids.data(),
        d_seq_len.data(), d_ctx_len.data(), *stream_));

    std::vector<int32_t> h_in, h_pos;
    ASSERT_CUDA_SUCCESS(d_input_ids.to_vector(h_in, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos_ids.to_vector(h_pos, *stream_));
    EXPECT_EQ(h_in[0], 502);
    EXPECT_EQ(h_pos[0], 40);

    // 2. Test (cur_k + 1)-token Target Verification preparation from bonus_token + z_proposals
    ASSERT_CUDA_SUCCESS(PrepareTargetVerificationFromDevice(
        /*bonus_token=*/500, z_proposals.data(), /*cur_k=*/3,
        /*past_kv_len=*/40, /*total_seq_len=*/44, /*ctx_len=*/4,
        d_input_ids.data(), d_pos_ids.data(), d_last_ids.data(),
        d_seq_len.data(), d_ctx_len.data(), *stream_));

    std::vector<int32_t> h_last, h_seq, h_ctx;
    ASSERT_CUDA_SUCCESS(d_input_ids.to_vector(h_in, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos_ids.to_vector(h_pos, *stream_));
    ASSERT_CUDA_SUCCESS(d_last_ids.to_vector(h_last, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq_len.to_vector(h_seq, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx_len.to_vector(h_ctx, *stream_));

    EXPECT_EQ(h_in, (std::vector<int32_t>{500, 501, 502, 503}));
    EXPECT_EQ(h_pos, (std::vector<int32_t>{40, 41, 42, 43}));
    EXPECT_EQ(h_last, (std::vector<int32_t>{1, 2, 3, 4}));
    EXPECT_EQ(h_seq[0], 44);
    EXPECT_EQ(h_ctx[0], 4);
}

// Verifies pure-GPU Paged KV Cache block offset initialization (replaces raw H2D cudaMemcpy)
TEST_F(TensorPrepKernelsTest, InitKvCacheBlockOffsets_PopulatesKAndVStridesOnGpu) {
    constexpr int32_t kActiveBlocks = 4;
    constexpr int32_t kMaxBlocksPerSeq = 8;
    constexpr int32_t kNumLayers = 28;

    cuda::Block<int32_t> d_offsets;
    ASSERT_CUDA_SUCCESS(d_offsets.resize_fill(2 * kMaxBlocksPerSeq, 0, *stream_));

    ASSERT_CUDA_SUCCESS(InitKvCacheBlockOffsets(
        d_offsets.data(), kActiveBlocks, kMaxBlocksPerSeq, kNumLayers, *stream_));

    std::vector<int32_t> h_offsets;
    ASSERT_CUDA_SUCCESS(d_offsets.to_vector(h_offsets, *stream_));

    for (int32_t b = 0; b < kActiveBlocks; ++b) {
        EXPECT_EQ(h_offsets[b], 2 * b * kNumLayers);
        EXPECT_EQ(h_offsets[kMaxBlocksPerSeq + b], 2 * b * kNumLayers + 1);
    }
    for (int32_t b = kActiveBlocks; b < kMaxBlocksPerSeq; ++b) {
        EXPECT_EQ(h_offsets[b], 0);
        EXPECT_EQ(h_offsets[kMaxBlocksPerSeq + b], 0);
    }
}

} // namespace mespdec
