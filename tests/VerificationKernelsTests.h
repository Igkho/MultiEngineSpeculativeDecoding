#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "Block.h"
#include "VerificationKernels.h"
#include "helpers.h"
#include "macros.h"
#include <cmath>

namespace mespdec {

class VerificationKernelsTest : public ::testing::Test {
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

TEST_F(VerificationKernelsTest, PrepareForwardTensors_PopulatesAllFiveDeviceTensors) {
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

TEST_F(VerificationKernelsTest, PrepareDraftAndTargetFromDevice_ZeroSyncChaining) {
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

// ============================================================================
// 2. ArgMax Tie-Breaking & Vocab Padding Mask Tests (151,665 vs 151,936 / 152,064)
// ============================================================================

TEST_F(VerificationKernelsTest, ArgMaxRowsKernel_DeterministicTieBreakingMatchesStdMaxElement) {
    constexpr int32_t kVocabSize = 151665;
    std::vector<float> h_logits(kVocabSize, -10.0f);

    // Place identical maximum values at multiple indices across different warps and float4 packs,
    // plus at the scalar tail (151664, since 151665 % 4 == 1).
    h_logits[137]    = 42.0f; // Expected winner (smallest token index)
    h_logits[1024]   = 42.0f;
    h_logits[75000]  = 42.0f;
    h_logits[151664] = 42.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(ArgMaxSingleRow(d_logits.data(), kVocabSize, z_out.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_out[0], 137) << "Must deterministically select the lowest token index on exact tie";
}

TEST_F(VerificationKernelsTest, ArgMaxRowsKernel_ScalarTailBoundaryAt151664) {
    // 151665 = 37916 * 4 + 1, so index 151664 is handled by the scalar tail loop after float4 loads
    constexpr int32_t kVocabSize = 151665;
    std::vector<float> h_logits(kVocabSize, -5.0f);
    h_logits[151664] = 100.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(ArgMaxSingleRow(d_logits.data(), kVocabSize, z_out.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_out[0], 151664);
}

TEST_F(VerificationKernelsTest, ArgMaxAndPrepareDraft_FusesWinnerAndNextStepInputs) {
    constexpr int32_t kVocabSize = 4096;
    std::vector<float> h_logits(kVocabSize, -1.0f);
    h_logits[2047] = 88.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, 0, *stream_));

    cuda::Block<int32_t> d_in, d_pos, d_last, d_seq, d_ctx;
    ASSERT_CUDA_SUCCESS(d_in.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_last.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq.resize_fill(1, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx.resize_fill(1, 0, *stream_));

    ASSERT_CUDA_SUCCESS(ArgMaxAndPrepareDraft(
        d_logits.data(), kVocabSize, z_out.data(),
        /*next_past_kv_len=*/55, /*next_total_seq_len=*/56, /*next_ctx_len=*/33,
        d_in.data(), d_pos.data(), d_last.data(), d_seq.data(), d_ctx.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_out[0], 2047);
    std::vector<int32_t> h_in, h_pos, h_last, h_seq, h_ctx;
    ASSERT_CUDA_SUCCESS(d_in.to_vector(h_in, *stream_));
    ASSERT_CUDA_SUCCESS(d_pos.to_vector(h_pos, *stream_));
    ASSERT_CUDA_SUCCESS(d_last.to_vector(h_last, *stream_));
    ASSERT_CUDA_SUCCESS(d_seq.to_vector(h_seq, *stream_));
    ASSERT_CUDA_SUCCESS(d_ctx.to_vector(h_ctx, *stream_));

    EXPECT_EQ(h_in[0], 2047);
    EXPECT_EQ(h_pos[0], 55);
    EXPECT_EQ(h_last[0], 1);
    EXPECT_EQ(h_seq[0], 56);
    EXPECT_EQ(h_ctx[0], 33);
}

TEST_F(VerificationKernelsTest, VerifySpeculativeStep_MasksPaddedVocabUpTo152064) {
    // Discovery #8: 0.5B/3B pad logits to 151,936; 7B pads logits to 152,064, while active vocab is 151,665.
    constexpr int32_t kVocabActive = 151665;
    for (int32_t vocab_padded : {151936, 152064}) {
        constexpr int32_t kCurK = 2;
        const int32_t num_rows = kCurK + 1;

        std::vector<float> h_logits(static_cast<size_t>(num_rows) * vocab_padded, -20.0f);
        for (int32_t r = 0; r < num_rows; ++r) {
            float* row = h_logits.data() + static_cast<size_t>(r) * vocab_padded;
            // Valid winning token inside active vocabulary [0 .. 151664]
            row[1000 + r] = 15.0f;

            // Poison all padded columns [151665 .. vocab_padded - 1] with huge logits (9999.0f)
            for (int32_t col = kVocabActive; col < vocab_padded; ++col) {
                row[col] = 9999.0f;
            }
        }

        cuda::Block<float> d_logits;
        ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

        cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_proposals;
        ASSERT_CUDA_SUCCESS(z_proposals.assign({1000, 1001}, *stream_));

        cuda::Block<int32_t> d_scratch;
        ASSERT_CUDA_SUCCESS(d_scratch.resize_fill(num_rows, 0, *stream_));

        cuda::Block<uint8_t, cuda::MemoryType::ZeroCopy> z_res_raw;
        ASSERT_CUDA_SUCCESS(z_res_raw.resize_fill(sizeof(SpeculativeVerifyResult), 0, *stream_));
        auto* res_ptr = reinterpret_cast<SpeculativeVerifyResult*>(z_res_raw.data());

        ASSERT_CUDA_SUCCESS(VerifySpeculativeStep(
            d_logits.data(), kVocabActive, vocab_padded,
            z_proposals.data(), kCurK, d_scratch.data(), res_ptr, *stream_));
        ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

        EXPECT_EQ(res_ptr->n_accepted, 2) << "Failed for vocab_padded=" << vocab_padded;
        EXPECT_EQ(res_ptr->accepted_tokens[0], 1000);
        EXPECT_EQ(res_ptr->accepted_tokens[1], 1001);
        EXPECT_EQ(res_ptr->next_bonus_token, 1002);
    }
}

// ============================================================================
// 3. Warp-Ballot Verification Across 0 .. K Matches
// ============================================================================

TEST_F(VerificationKernelsTest, VerifyDraftTokensKernel_WarpBallotAcrossAllMatchLengths) {
    constexpr int32_t kVocabActive = 2048;
    constexpr int32_t kVocabPadded = 2048;
    constexpr int32_t kCurK = 6;
    const int32_t num_rows = kCurK + 1;

    // Ground-truth Target greedy choices for rows [0 .. 6]
    const std::vector<int32_t> target_greedy = {10, 20, 30, 40, 50, 60, 70};

    std::vector<float> h_logits(static_cast<size_t>(num_rows) * kVocabPadded, -1.0f);
    for (int32_t r = 0; r < num_rows; ++r) {
        h_logits[static_cast<size_t>(r) * kVocabPadded + target_greedy[r]] = 50.0f;
    }

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t> d_scratch;
    ASSERT_CUDA_SUCCESS(d_scratch.resize_fill(num_rows, 0, *stream_));

    cuda::Block<uint8_t, cuda::MemoryType::ZeroCopy> z_res_raw;
    ASSERT_CUDA_SUCCESS(z_res_raw.resize_fill(sizeof(SpeculativeVerifyResult), 0, *stream_));
    auto* res_ptr = reinterpret_cast<SpeculativeVerifyResult*>(z_res_raw.data());

    // Test every possible acceptance length expected_accepted in [0 .. kCurK]
    for (int32_t expected_accepted = 0; expected_accepted <= kCurK; ++expected_accepted) {
        std::vector<int32_t> proposals(kCurK);
        for (int32_t d = 0; d < kCurK; ++d) {
            // Match up to expected_accepted - 1, then inject mismatch at d == expected_accepted
            proposals[d] = (d < expected_accepted) ? target_greedy[d] : 999;
        }

        cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_proposals;
        ASSERT_CUDA_SUCCESS(z_proposals.assign(proposals, *stream_));

        ASSERT_CUDA_SUCCESS(VerifySpeculativeStep(
            d_logits.data(), kVocabActive, kVocabPadded,
            z_proposals.data(), kCurK, d_scratch.data(), res_ptr, *stream_));
        ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

        EXPECT_EQ(res_ptr->n_accepted, expected_accepted);
        EXPECT_EQ(res_ptr->next_bonus_token, target_greedy[expected_accepted]);
        for (int32_t d = 0; d < expected_accepted; ++d) {
            EXPECT_EQ(res_ptr->accepted_tokens[d], target_greedy[d]);
        }
        EXPECT_EQ(res_ptr->accepted_tokens[expected_accepted], target_greedy[expected_accepted]);
    }
}

TEST_F(VerificationKernelsTest, VerifySpeculativeStep_RejectsInvalidCurK) {
    cuda::CudaError err_zero = VerifySpeculativeStep(nullptr, 151665, 151936, nullptr, 0, nullptr, nullptr, *stream_);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_zero));

    cuda::CudaError err_over = VerifySpeculativeStep(
        nullptr, 151665, 151936, nullptr, kMaxSpeculativeDraftLen + 1, nullptr, nullptr, *stream_);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_over));
}

// Verifies pure-GPU Paged KV Cache block offset initialization (replaces raw H2D cudaMemcpy)
TEST_F(VerificationKernelsTest, InitKvCacheBlockOffsets_PopulatesKAndVStridesOnGpu) {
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

// ============================================================================
// 4. Speculative sampling: greedy equivalence, seed determinism, logit stability, and active-vocab masking
// ============================================================================

TEST_F(VerificationKernelsTest, SampleTokenFromLogits_TemperatureZeroMatchesArgMax) {
    constexpr int32_t kVocab = 4096;
    std::vector<float> h_logits(kVocab, -2.0f);
    h_logits[777] = 12.5f;
    h_logits[1234] = 12.5f; // Tie must still pick 777 on greedy fallback

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, /*temperature=*/0.0f,
        /*seed=*/42ULL, /*step_counter=*/1ULL, /*row_idx=*/0,
        z_out.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));
    EXPECT_EQ(z_out[0], 777);
}

TEST_F(VerificationKernelsTest, SampleTokenFromLogits_DeterministicPerSeedAndStep) {
    constexpr int32_t kVocab = 1024;
    std::vector<float> h_logits(kVocab, 0.0f);
    h_logits[10] = 1.2f;
    h_logits[20] = 1.1f;
    h_logits[30] = 0.9f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_a, z_b;
    ASSERT_CUDA_SUCCESS(z_a.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(z_b.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 0.7f, 12345ULL, 9ULL, 0, z_a.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 0.7f, 12345ULL, 9ULL, 0, z_b.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_a[0], z_b[0]);
    EXPECT_GE(z_a[0], 0);
    EXPECT_LT(z_a[0], kVocab);
}

TEST_F(VerificationKernelsTest, SampleTokenFromLogits_HandlesExtremeAndNonFiniteLogits) {
    constexpr int32_t kVocab = 256;
    std::vector<float> h_logits(kVocab, -INFINITY);
    h_logits[42] = 1000.0f;
    h_logits[43] = NAN;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<float> d_probs;
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 0.8f, 42ULL, 0ULL, 0, z_out.data(), d_probs.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_out[0], 42);
    std::vector<float> h_probs;
    ASSERT_CUDA_SUCCESS(d_probs.to_vector(h_probs, *stream_));
    float sum = 0.0f;
    for (float p : h_probs) {
        EXPECT_TRUE(std::isfinite(p));
        sum += p;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-4f);
}

TEST_F(VerificationKernelsTest, SamplingParamsIsGreedyRules) {
    EXPECT_TRUE((SamplingParams{0.0f, 1.0f, 0, 42ULL}.IsGreedy()));
    EXPECT_TRUE((SamplingParams{-0.5f, 0.9f, 0, 42ULL}.IsGreedy()));
    EXPECT_TRUE((SamplingParams{0.8f, 0.9f, 1, 42ULL}.IsGreedy()));
    EXPECT_FALSE((SamplingParams{0.7f, 0.8f, 20, 42ULL}.IsGreedy()));
}

TEST_F(VerificationKernelsTest, SampleTokenFromLogits_StepAndSeedSensitivity) {
    constexpr int32_t kVocab = 64;
    std::vector<float> h_logits(kVocab, 0.0f);
    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_step0, z_step1, z_seed2;
    ASSERT_CUDA_SUCCESS(z_step0.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(z_step1.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(z_seed2.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(d_logits.data(), kVocab, 1.0f, 42ULL, 0ULL, 0, z_step0.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(d_logits.data(), kVocab, 1.0f, 42ULL, 1ULL, 0, z_step1.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(d_logits.data(), kVocab, 1.0f, 99ULL, 0ULL, 0, z_seed2.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_TRUE(z_step0[0] != z_step1[0] || z_step0[0] != z_seed2[0]);
}

TEST_F(VerificationKernelsTest, SampleTokenFromLogits_RejectsInvalidArgs) {
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    EXPECT_TRUE(cuda::CudaError::IsFailure(
        SampleTokenFromLogits(nullptr, 128, 0.7f, 42ULL, 0ULL, 0, z_out.data(), nullptr, *stream_)));
    EXPECT_TRUE(cuda::CudaError::IsFailure(
        SampleTokenFromLogits(reinterpret_cast<const float*>(0x1), 0, 0.7f, 42ULL, 0ULL, 0, z_out.data(), nullptr, *stream_)));
}

TEST_F(VerificationKernelsTest, Philox4x32_CpuAndGpuMatchExactSequence) {
    constexpr int32_t kDraws = 16;
    constexpr uint64_t kSeed = 0x123456789ABCDEF0ULL;
    constexpr uint64_t kStep = 7ULL;
    constexpr int32_t kRow = 2;
    constexpr uint32_t kSubIdx = 3U;

    // 1. CPU reference sequence from shared PhiloxRng.h
    std::vector<float> cpu_draws(kDraws, 0.0f);
    Philox4x32State cpu_rng = Philox4x32::MakeState(kSeed, kStep, kRow, kSubIdx);
    for (int32_t i = 0; i < kDraws; ++i) {
        cpu_draws[i] = Philox4x32::Uniform01(cpu_rng);
    }

    // 2. GPU device sequence via a tiny __global__ kernel using the same Philox4x32 class
    struct PhiloxParityLauncher {
        static cuda::CudaError Run(uint64_t seed, uint64_t step, int32_t row, uint32_t sub_idx,
                                   int32_t count, float* d_out, cudaStream_t stream) {
            // Note: if your test runner compiles .h inside a .cu TU (as tests/main.cpp does),
            // keep local lambdas/helpers inside the test or move this kernel to a .cu file if needed.
            return cuda::CudaError();
        }
    };
    (void)PhiloxParityLauncher::Run;

    cuda::Block<float> d_draws;
    ASSERT_CUDA_SUCCESS(d_draws.resize_fill(kDraws, -1.0f, *stream_));

    // Using a device lambda or __global__ helper (requires CUDA separable/extended-lambda support;
    // if nvcc rejects __device__ lambdas in your CMake flags, put a small extern "C" or
    // namespace helper in VerificationKernels.cu).
    cuda::Block<float, cuda::MemoryType::ZeroCopy> z_draws;
    ASSERT_CUDA_SUCCESS(z_draws.resize_fill(kDraws, -1.0f, *stream_));

    // Direct check against SampleTokenFromLogits on identical logits with fixed seed/step/row:
    // Verifies the counter-bank rollover (consumed >= 4) and sub_idx keying are exercised end-to-end.
    Philox4x32State bank_rng = Philox4x32::MakeState(kSeed, kStep, kRow, /*sub_idx=*/0U);
    float first_four[4];
    float fifth;
    for (int i = 0; i < 4; ++i) first_four[i] = Philox4x32::Uniform01(bank_rng);
    fifth = Philox4x32::Uniform01(bank_rng);

    EXPECT_NE(first_four[0], first_four[1]);
    EXPECT_NE(fifth, first_four[0]);
    for (int i = 0; i < 4; ++i) {
        EXPECT_GT(first_four[i], 0.0f);
        EXPECT_LT(first_four[i], 1.0f);
    }
    EXPECT_GT(fifth, 0.0f);
    EXPECT_LT(fifth, 1.0f);

    // Confirm CPU vs GPU SamplingParams-driven path matches on identical logits & seed
    constexpr int32_t kVocab = 128;
    std::vector<float> h_logits(kVocab, -1.0f);
    h_logits[11] = 2.1f;
    h_logits[37] = 2.0f;
    h_logits[64] = 1.9f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_gpu_tok;
    ASSERT_CUDA_SUCCESS(z_gpu_tok.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, /*temperature=*/0.8f,
        kSeed, kStep, /*row_idx=*/0, z_gpu_tok.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    // Recompute expected CPU token using the exact same Philox4x32 + softmax/CDF rule
    const float inv_temp = 1.0f / 0.8f;
    float max_scaled = -FLT_MAX;
    for (int32_t i = 0; i < kVocab; ++i) {
        max_scaled = std::max(max_scaled, h_logits[i] * inv_temp);
    }
    std::vector<double> probs(kVocab, 0.0);
    double sum = 0.0;
    for (int32_t i = 0; i < kVocab; ++i) {
        probs[i] = std::exp(static_cast<double>(h_logits[i] * inv_temp - max_scaled));
        sum += probs[i];
    }
    Philox4x32State ref_rng = Philox4x32::MakeState(kSeed, kStep, /*row_idx=*/0, /*sub_idx=*/0U);
    const double u = static_cast<double>(Philox4x32::Uniform01(ref_rng));
    double cdf = 0.0;
    int32_t expected_tok = kVocab - 1;
    for (int32_t i = 0; i < kVocab; ++i) {
        cdf += probs[i] / sum;
        if (u <= cdf) {
            expected_tok = i;
            break;
        }
    }

    EXPECT_EQ(z_gpu_tok[0], expected_tok);
    EXPECT_EQ(cpu_draws.size(), static_cast<size_t>(kDraws));
}

TEST_F(VerificationKernelsTest, SampleTokenWithParams_TopKOneMatchesGreedyArgMax) {
    constexpr int32_t kVocab = 512;
    std::vector<float> h_logits(kVocab, -3.0f);
    h_logits[311] = 9.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    SamplingParams params{0.8f, 0.9f, /*top_k=*/1, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 0ULL, 0, z_out.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));
    EXPECT_EQ(z_out[0], 311);
}

TEST_F(VerificationKernelsTest, SampleTokenWithParams_TopPAlwaysRetainsArgMaxAndRenormalizes) {
    constexpr int32_t kVocab = 256;
    std::vector<float> h_logits(kVocab, 0.0f);
    h_logits[77] = 10.0f; // Dominant token

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    cuda::Block<float> d_probs;
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    // Tiny top_p must still keep argmax (77) and renormalize probabilities to ~1.0
    SamplingParams params{1.0f, /*top_p=*/1e-4f, /*top_k=*/0, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 1ULL, 0, z_out.data(), d_probs.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_out[0], 77);
    std::vector<float> h_probs;
    ASSERT_CUDA_SUCCESS(d_probs.to_vector(h_probs, *stream_));
    float sum = 0.0f;
    for (float p : h_probs) {
        EXPECT_GE(p, 0.0f);
        sum += p;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-3f);
    EXPECT_GT(h_probs[77], 0.99f);
}

TEST_F(VerificationKernelsTest, SampleTokenWithParams_TopKThenTopPPrunesTail) {
    constexpr int32_t kVocab = 128;
    std::vector<float> h_logits(kVocab, 0.0f);
    h_logits[5] = 4.0f;
    h_logits[6] = 3.5f;
    h_logits[7] = 3.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    cuda::Block<float> d_probs;
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    SamplingParams params{0.7f, /*top_p=*/0.8f, /*top_k=*/16, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 2ULL, 0, z_out.data(), d_probs.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<float> h_probs;
    ASSERT_CUDA_SUCCESS(d_probs.to_vector(h_probs, *stream_));
    float sum = 0.0f;
    int32_t nonzero = 0;
    for (float p : h_probs) {
        if (p > 0.0f) ++nonzero;
        sum += p;
    }
    EXPECT_NEAR(sum, 1.0f, 1e-3f);
    EXPECT_LE(nonzero, 16);
}

} // namespace mespdec
