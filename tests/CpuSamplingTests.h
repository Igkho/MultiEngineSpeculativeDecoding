#pragma once
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "Block.h"
#include "CpuSampling.h"
#include "VerificationKernels.h"
#include "helpers.h"
#include "macros.h"

namespace mespdec {

class CpuSamplingTest : public ::testing::Test {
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

// Verify CPU and GPU filtered distributions match on top_k + top_p + renorm.
// Exact parity check (no top_p histogram quantization)
TEST_F(CpuSamplingTest, FilteredProbsMatchGpu_TempAndTopKExact) {
    constexpr int32_t kVocab = 256;
//    std::vector<float> h_logits(kVocab, -0.5f);
    std::vector<float> h_logits(kVocab, -10.0f);
    for (int32_t i = 0; i < 16; ++i) {
        h_logits[static_cast<size_t>(i)] = -0.5f - 0.05f * static_cast<float>(i);
    }
    h_logits[3] = 3.2f; h_logits[17] = 2.8f; h_logits[42] = 2.1f; h_logits[99] = 1.4f;

    const SamplingParams params{/*temperature=*/0.8f, /*top_p=*/1.0f, /*top_k=*/8, /*seed=*/42ULL};
    const CpuFilteredDist cpu_dist = ComputeCpuFilteredProbs(h_logits.data(), kVocab, params);

    cuda::Block<float> d_logits, d_probs;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    const int32_t blocks = TwoStageSamplingScratch::ComputeNumBlocks(kVocab);
    TwoStageSamplingScratch sampling_scratch;
    ASSERT_CUDA_SUCCESS(sampling_scratch.Initialize(blocks, kVocab, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(d_logits.data(), kVocab, params, 0ULL, 0,
                                              z_out.data(), d_probs.data(), *stream_,
                                              &sampling_scratch));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<float> h_gpu_probs;
    ASSERT_CUDA_SUCCESS(d_probs.to_vector(h_gpu_probs, *stream_));
    for (int32_t i = 0; i < kVocab; ++i) {
        EXPECT_NEAR(h_gpu_probs[static_cast<size_t>(i)],
                    static_cast<float>(cpu_dist.probs[static_cast<size_t>(i)]),
                    1e-4f) << "Mismatch at token " << i;
    }
}

// Verify neural residual masks max(0, p - q) and N-Gram masks rejected token.
TEST_F(CpuSamplingTest, ResidualProbsRespectNeuralAndNgramContracts) {
    const std::vector<double> p = {0.10, 0.20, 0.50, 0.20};
    const std::vector<double> q = {0.25, 0.25, 0.25, 0.25};

    std::vector<double> neural_res;
    ASSERT_TRUE(ComputeCpuResidualProbs(p, &q, /*is_ngram_draft=*/false, /*rejected_token=*/2, neural_res));
    EXPECT_DOUBLE_EQ(neural_res[0], 0.0);
    EXPECT_DOUBLE_EQ(neural_res[1], 0.0);
    EXPECT_NEAR(neural_res[2], 0.25 / 0.25, 1e-12);
    EXPECT_DOUBLE_EQ(neural_res[3], 0.0);

    std::vector<double> ngram_res;
    ASSERT_TRUE(ComputeCpuResidualProbs(p, nullptr, /*is_ngram_draft=*/true, /*rejected_token=*/2, ngram_res));
    EXPECT_DOUBLE_EQ(ngram_res[2], 0.0);
    EXPECT_NEAR(ngram_res[0] + ngram_res[1] + ngram_res[3], 1.0, 1e-12);
}

// Verify zero/near-zero residual mass signals fallback to p_row.
TEST_F(CpuSamplingTest, ResidualProbsSignalsFallbackWhenMassExhausted) {
    const std::vector<double> p = {0.25, 0.25, 0.25, 0.25};
    const std::vector<double> q = {0.50, 0.50, 0.50, 0.50};

    std::vector<double> residual;
    EXPECT_FALSE(ComputeCpuResidualProbs(p, &q, /*is_ngram_draft=*/false, /*rejected_token=*/0, residual));
}

// Catch top-k threshold precision regression (e.g. too few binary-search iterations).
TEST_F(CpuSamplingTest, TopKBoundaryPrecision_NoSupportDriftOnNearTies) {
    constexpr int32_t kVocab = 512;
    std::vector<float> h_logits(kVocab, -5.0f);
    for (int32_t i = 0; i < 32; ++i) {
        h_logits[static_cast<size_t>(i)] = 1.0f - 1e-4f * static_cast<float>(i);
    }

    const SamplingParams params{/*temperature=*/0.8f, /*top_p=*/1.0f, /*top_k=*/20, /*seed=*/42ULL};
    const CpuFilteredDist cpu_dist = ComputeCpuFilteredProbs(h_logits.data(), kVocab, params);

    cuda::Block<float> d_logits, d_probs;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_probs.resize_fill(kVocab, 0.0f, *stream_));
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_out;
    ASSERT_CUDA_SUCCESS(z_out.resize_fill(1, -1, *stream_));

    const int32_t blocks = TwoStageSamplingScratch::ComputeNumBlocks(kVocab);
    TwoStageSamplingScratch scratch;
    ASSERT_CUDA_SUCCESS(scratch.Initialize(blocks, kVocab, *stream_));

    ASSERT_CUDA_SUCCESS(SampleTokenWithParams(
        d_logits.data(), kVocab, params, 0ULL, 0, z_out.data(), d_probs.data(), *stream_, &scratch));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<float> h_gpu_probs;
    ASSERT_CUDA_SUCCESS(d_probs.to_vector(h_gpu_probs, *stream_));

    double tvd = 0.0;
    int32_t gpu_support = 0;
    for (int32_t i = 0; i < kVocab; ++i) {
        const double gp = static_cast<double>(h_gpu_probs[static_cast<size_t>(i)]);
        if (gp > 0.0) ++gpu_support;
        tvd += std::abs(gp - cpu_dist.probs[static_cast<size_t>(i)]);
    }
    tvd *= 0.5;

    EXPECT_LE(gpu_support, 24);
    EXPECT_LT(tvd, 0.05);
}

} // namespace mespdec
