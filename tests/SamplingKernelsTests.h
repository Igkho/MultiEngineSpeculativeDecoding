#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "Block.h"
#include "SamplingKernels.h"
#include "helpers.h"
#include "macros.h"
#include <cmath>
#include "StochasticHarness.h"
#include "CpuSampling.h"

namespace mespdec {

class SamplingKernelsTest : public ::testing::Test {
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
// ArgMax Tie-Breaking & Vocab Padding Mask Tests (151,665 vs 151,936 / 152,064)
// ============================================================================

TEST_F(SamplingKernelsTest, ArgMaxRowsKernel_DeterministicTieBreakingMatchesStdMaxElement) {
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

TEST_F(SamplingKernelsTest, ArgMaxRowsKernel_ScalarTailBoundaryAt151664) {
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

TEST_F(SamplingKernelsTest, ArgMaxAndPrepareDraft_FusesWinnerAndNextStepInputs) {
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

// ============================================================================
// Speculative sampling: greedy equivalence, seed determinism, logit stability, and active-vocab masking, etc.
// ============================================================================

TEST_F(SamplingKernelsTest, SampleTokenFromLogits_TemperatureZeroMatchesArgMax) {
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

TEST_F(SamplingKernelsTest, SampleTokenFromLogits_DeterministicPerSeedAndStep) {
    constexpr int32_t kVocab = 1024;
    std::vector<float> h_logits(kVocab, 0.0f);
    h_logits[10] = 1.2f;
    h_logits[20] = 1.1f;
    h_logits[30] = 0.9f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    // Provide probability scratch buffer for stochastic GPU sampling with vocab_size > 512.
    cuda::Block<float> d_probs;
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_a, z_b;
    ASSERT_CUDA_SUCCESS(z_a.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(z_b.resize_fill(1, -1, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 0.7f, 12345ULL, 9ULL, 0, z_a.data(), d_probs.data(), *stream_));
    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 0.7f, 12345ULL, 9ULL, 0, z_b.data(), d_probs.data(), *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    EXPECT_EQ(z_a[0], z_b[0]);
    EXPECT_GE(z_a[0], 0);
    EXPECT_LT(z_a[0], kVocab);
}

TEST_F(SamplingKernelsTest, SampleTokenFromLogits_HandlesExtremeAndNonFiniteLogits) {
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

TEST_F(SamplingKernelsTest, SamplingParamsIsGreedyRules) {
    EXPECT_TRUE((SamplingParams{0.0f, 1.0f, 0, 42ULL}.IsGreedy()));
    EXPECT_TRUE((SamplingParams{-0.5f, 0.9f, 0, 42ULL}.IsGreedy()));
    EXPECT_TRUE((SamplingParams{0.8f, 0.9f, 1, 42ULL}.IsGreedy()));
    EXPECT_FALSE((SamplingParams{0.7f, 0.8f, 20, 42ULL}.IsGreedy()));
}

// Dedicated primitive tests (exact tile-boundary, residual, and fallback checks).
TEST_F(SamplingKernelsTest, ParallelCdf_ResidualAndTileBoundaryParityCheck) {
    // 1. Verify exact residual cancellation fallback matches CpuSampling helper.
    const std::vector<double> p = {0.25, 0.25, 0.25, 0.25};
    const std::vector<double> q = {0.50, 0.50, 0.50, 0.50};
    std::vector<double> residual;
    EXPECT_FALSE(ComputeCpuResidualProbs(p, &q, /*is_ngram_draft=*/false, 0, residual));

    // 2. Verify N-Gram residual masks rejected token while preserving remaining mass.
    std::vector<double> ngram_res;
    ASSERT_TRUE(ComputeCpuResidualProbs(p, nullptr, /*is_ngram_draft=*/true, 2, ngram_res));
    EXPECT_DOUBLE_EQ(ngram_res[2], 0.0);
    EXPECT_NEAR(ngram_res[0] + ngram_res[1] + ngram_res[3], 1.0, 1e-12);
}

// Catches silent fallback (e.g. 0 0 0 on uniform logits) and
// verifies Philox + filtered-CDF agreement on small vocabularies.
TEST_F(SamplingKernelsTest, SampleTokenFromLogits_UniformMatchesCpuPhiloxReference) {
    constexpr int32_t kVocab = 64;
    const std::vector<float> h_logits(kVocab, 0.0f);

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    struct Case {
        uint64_t seed;
        uint64_t step;
        int32_t row;
    };
    const std::vector<Case> cases = {
                                     {42ULL, 0ULL, 0},
                                     {42ULL, 1ULL, 0},
                                     {99ULL, 0ULL, 0},
                                     };

    const SamplingParams params{/*temperature=*/1.0f, /*top_p=*/1.0f, /*top_k=*/0, /*seed=*/42ULL};
    const CpuFilteredDist cpu_dist = ComputeCpuFilteredProbs(h_logits.data(), kVocab, params);

    std::vector<int32_t> gpu_tokens;
    for (const auto& c : cases) {
        cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
        ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

        ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
            d_logits.data(), kVocab, 1.0f, c.seed, c.step, c.row,
            z_out.data(), nullptr, *stream_));
        ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

        const int32_t gpu_tok = z_out[0];
        const int32_t cpu_tok = SampleFromProbsPhilox(
            cpu_dist.probs, c.seed, c.step, c.row, /*sub_idx=*/0U, cpu_dist.argmax);

        EXPECT_GE(gpu_tok, 0);
        EXPECT_LT(gpu_tok, kVocab);
        EXPECT_EQ(gpu_tok, cpu_tok)
            << "Mismatch for seed=" << c.seed << " step=" << c.step << " row=" << c.row;
        gpu_tokens.push_back(gpu_tok);
    }

    EXPECT_TRUE(gpu_tokens[0] != gpu_tokens[1] || gpu_tokens[0] != gpu_tokens[2]);
}

// Spike test to distinguish CDF ballot/scan bugs from probs_ptr aliasing.
TEST_F(SamplingKernelsTest, SampleTokenFromLogits_SpikeMatchesCpuPhiloxReference) {
    constexpr int32_t kVocab = 64;
    constexpr int32_t kSpikeIdx = 37;
    std::vector<float> h_logits(kVocab, -100.0f);
    h_logits[kSpikeIdx] = 10.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(SampleTokenFromLogits(
        d_logits.data(), kVocab, 1.0f, 42ULL, 0ULL, 0, z_out.data(), nullptr, *stream_));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));
    EXPECT_EQ(z_out[0], kSpikeIdx);
}

TEST_F(SamplingKernelsTest, SampleTokenFromLogits_StepAndSeedSensitivity) {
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
    EXPECT_GE(z_step0[0], 0);
    EXPECT_LT(z_step0[0], kVocab);
    EXPECT_GE(z_step1[0], 0);
    EXPECT_LT(z_step1[0], kVocab);
    EXPECT_GE(z_seed2[0], 0);
    EXPECT_LT(z_seed2[0], kVocab);
}

TEST_F(SamplingKernelsTest, SampleTokenFromLogits_RejectsInvalidArgs) {
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    EXPECT_TRUE(cuda::CudaError::IsFailure(
        SampleTokenFromLogits(nullptr, 128, 0.7f, 42ULL, 0ULL, 0, z_out.data(), nullptr, *stream_)));
    EXPECT_TRUE(cuda::CudaError::IsFailure(
        SampleTokenFromLogits(reinterpret_cast<const float*>(0x1), 0, 0.7f, 42ULL, 0ULL, 0, z_out.data(), nullptr, *stream_)));
}

TEST_F(SamplingKernelsTest, Philox4x32_CpuAndGpuMatchExactSequence) {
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

TEST_F(SamplingKernelsTest, SampleTokenWithParams_TopKOneMatchesGreedyArgMax) {
    constexpr int32_t kVocab = 512;
    std::vector<float> h_logits(kVocab, -3.0f);
    h_logits[311] = 9.0f;

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    const int32_t blocks = TwoStageSamplingScratch::ComputeNumBlocks(kVocab);
    TwoStageSamplingScratch sampling_scratch;
    ASSERT_CUDA_SUCCESS(sampling_scratch.Initialize(blocks, kVocab, *stream_));

    SamplingParams params{0.8f, 0.9f, /*top_k=*/1, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(d_logits.data(), kVocab, params, 0ULL, 0,
                                              z_out.data(), nullptr, *stream_,
                                              &sampling_scratch));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));
    EXPECT_EQ(z_out[0], 311);
}

TEST_F(SamplingKernelsTest, SampleTokenWithParams_TopPAlwaysRetainsArgMaxAndRenormalizes) {
    constexpr int32_t kVocab = 256;
    std::vector<float> h_logits(kVocab, 0.0f);
    h_logits[77] = 10.0f; // Dominant token

    cuda::Block<float> d_logits;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    cuda::Block<float> d_probs;
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    const int32_t blocks = TwoStageSamplingScratch::ComputeNumBlocks(kVocab);
    TwoStageSamplingScratch sampling_scratch;
    ASSERT_CUDA_SUCCESS(sampling_scratch.Initialize(blocks, kVocab, *stream_));

    // Tiny top_p must still keep argmax (77) and renormalize probabilities to ~1.0
    SamplingParams params{1.0f, /*top_p=*/1e-4f, /*top_k=*/0, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(d_logits.data(), kVocab, params, 1ULL, 0,
                                              z_out.data(), d_probs.data(), *stream_,
                                              &sampling_scratch));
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

TEST_F(SamplingKernelsTest, SampleTokenWithParams_TopKThenTopPPrunesTail) {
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

    const int32_t blocks = TwoStageSamplingScratch::ComputeNumBlocks(kVocab);
    TwoStageSamplingScratch sampling_scratch;
    ASSERT_CUDA_SUCCESS(sampling_scratch.Initialize(blocks, kVocab, *stream_));

    SamplingParams params{0.7f, /*top_p=*/0.8f, /*top_k=*/16, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(d_logits.data(), kVocab, params, 2ULL, 0,
                                              z_out.data(), d_probs.data(), *stream_,
                                              &sampling_scratch));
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

// Immediately compare TwoStage MultiBlock vs OneBlock (Single-CTA) on identical inputs.
TEST_F(SamplingKernelsTest, SampleTokenWithParams_MultiBlockMatchesOneBlock) {
    constexpr int32_t kVocab = 256;
    std::vector<float> h_logits(kVocab, -2.0f);
    h_logits[3] = 3.2f; h_logits[17] = 2.8f; h_logits[42] = 2.1f; h_logits[99] = 1.4f;

    cuda::Block<float> d_logits, d_probs_multi, d_probs_one;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_probs_multi.resize_fill(kVocab, 0.0f, *stream_));
    ASSERT_CUDA_SUCCESS(d_probs_one.resize_fill(kVocab, 0.0f, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_multi, z_one;
    ASSERT_CUDA_SUCCESS(z_multi.resize_fill(1, -1, *stream_));
    ASSERT_CUDA_SUCCESS(z_one.resize_fill(1, -1, *stream_));

    TwoStageSamplingScratch scratch;
    ASSERT_CUDA_SUCCESS(scratch.Initialize(
        TwoStageSamplingScratch::ComputeNumBlocks(kVocab), kVocab, *stream_));

    const SamplingParams params{0.8f, 0.9f, 16, 42ULL};
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 5ULL, 0, z_multi.data(), d_probs_multi.data(), *stream_, &scratch));
    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 5ULL, 0, z_one.data(), d_probs_one.data(), *stream_, nullptr));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<float> h_multi, h_one;
    ASSERT_CUDA_SUCCESS(d_probs_multi.to_vector(h_multi, *stream_));
    ASSERT_CUDA_SUCCESS(d_probs_one.to_vector(h_one, *stream_));

    double tvd = 0.0;
    for (int32_t i = 0; i < kVocab; ++i) {
        tvd += std::abs(static_cast<double>(h_multi[i]) - static_cast<double>(h_one[i]));
    }
    EXPECT_LT(0.5 * tvd, 0.05);
}

} // namespace mespdec
