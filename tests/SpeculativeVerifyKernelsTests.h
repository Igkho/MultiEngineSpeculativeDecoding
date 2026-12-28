#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "Block.h"
#include "SpeculativeVerifyKernels.h"
#include "helpers.h"
#include "macros.h"
#include <cmath>
#include "StochasticHarness.h"

namespace mespdec {

class SpeculativeVerifyKernelsTest : public ::testing::Test {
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

TEST_F(SpeculativeVerifyKernelsTest, VerifySpeculativeStep_MasksPaddedVocabUpTo152064) {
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
// Warp-Ballot Verification Across 0 .. K Matches
// ============================================================================

TEST_F(SpeculativeVerifyKernelsTest, VerifyDraftTokensKernel_WarpBallotAcrossAllMatchLengths) {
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

TEST_F(SpeculativeVerifyKernelsTest, VerifySpeculativeStep_RejectsInvalidCurK) {
    cuda::CudaError err_zero = VerifySpeculativeStep(nullptr, 151665, 151936, nullptr, 0, nullptr, nullptr, *stream_);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_zero));

    cuda::CudaError err_over = VerifySpeculativeStep(
        nullptr, 151665, 151936, nullptr, kMaxSpeculativeDraftLen + 1, nullptr, nullptr, *stream_);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_over));
}

namespace {

int32_t SampleCategoricalPhilox(const std::vector<float>& probs, Philox4x32State& rng) {
    const float u = Philox4x32::Uniform01(rng);
    float cdf = 0.0f;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (u <= cdf) {
            return static_cast<int32_t>(i);
        }
    }
    return static_cast<int32_t>(probs.size()) - 1;
}

} // namespace

TEST_F(SpeculativeVerifyKernelsTest, VerifySpeculativeStepStochastic_MatchesTargetDistribution) {
    constexpr int32_t kVocab = 4;
    constexpr int32_t kCurK = 1;
    // Default fast regression size; run with --gtest_filter=*Marginal10k* for higher power.
    constexpr int32_t kTrials = 1000;

    // Target row 0 (verified proposal) and row 1 (bonus distribution)
    std::vector<float> h_logits(2 * kVocab, 0.0f);
    h_logits[0] = 0.0f; h_logits[1] = 0.6f; h_logits[2] = 1.2f; h_logits[3] = 0.3f;
    h_logits[4] = 0.2f; h_logits[5] = 0.2f; h_logits[6] = 0.2f; h_logits[7] = 0.2f;

    // Draft distribution q != p (forces rejections on d_0 = 2 where q[2] > p[2])
    std::vector<float> h_q = {0.10f, 0.10f, 0.70f, 0.10f};

    const SamplingParams params{1.0f, 1.0f, 0, 42ULL};

    // Exact CPU target PMF p for row 0
    std::vector<double> p(kVocab, 0.0);
    double max_v = -1e30;
    for (int i = 0; i < kVocab; ++i) {
        max_v = std::max(max_v, static_cast<double>(h_logits[i]));
    }
    double sum = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        p[i] = std::exp(static_cast<double>(h_logits[i]) - max_v);
        sum += p[i];
    }
    for (int i = 0; i < kVocab; ++i) {
        p[i] /= sum;
    }

    cuda::Block<float> d_logits, d_q, d_p_scratch;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_q.assign(h_q, *stream_));
    ASSERT_CUDA_SUCCESS(d_p_scratch.resize_fill(2 * kVocab, 0.0f, *stream_));

    cuda::Block<uint32_t> d_flags;
    ASSERT_CUDA_SUCCESS(d_flags.resize_fill(kCurK, 0U, *stream_));
    cuda::Block<int32_t> d_choices;
    ASSERT_CUDA_SUCCESS(d_choices.resize_fill(2, 0, *stream_));

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_prop;
    ASSERT_CUDA_SUCCESS(z_prop.assign({2}, *stream_));
    cuda::Block<uint8_t, cuda::MemoryType::ZeroCopy> z_res_raw;
    ASSERT_CUDA_SUCCESS(z_res_raw.resize_fill(sizeof(SpeculativeVerifyResult), 0, *stream_));
    auto* res = reinterpret_cast<SpeculativeVerifyResult*>(z_res_raw.data());

    // Draw proposals d_0 ~ q using Philox4x32 (no std::mt19937 needed)
    Philox4x32State q_rng = Philox4x32::MakeState(12345ULL, 0ULL, 0, 99U);

    std::vector<int32_t> counts(kVocab, 0);
    int64_t accepted_trials = 0;
    int64_t bonus_trials = 0;
    std::vector<int32_t> accept_hist(kCurK + 1, 0);

    for (int32_t t = 0; t < kTrials; ++t) {
        z_prop[0] = SampleCategoricalPhilox(h_q, q_rng);

        ASSERT_CUDA_SUCCESS(VerifySpeculativeStepStochastic(
            d_logits.data(), kVocab, kVocab, z_prop.data(), d_q.data(),
            /*is_ngram_draft=*/false, kCurK, params, static_cast<uint64_t>(t),
            d_p_scratch.data(), d_flags.data(), d_choices.data(), res, *stream_));
        ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

            const int32_t n_acc = res->n_accepted;
        if (n_acc >= 0 && n_acc <= kCurK) {
            accept_hist[n_acc]++;
        }

        int32_t first_tok = -1;
        if (n_acc > 0) {
            accepted_trials++;
            first_tok = res->accepted_tokens[0];
        } else {
            bonus_trials++;
            first_tok = res->next_bonus_token;
        }

        ASSERT_GE(first_tok, 0);
        ASSERT_LT(first_tok, kVocab);
        counts[first_tok]++;
    }

    double max_tvd = 0.0;
    double chi2 = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        const double emp = static_cast<double>(counts[i]) / kTrials;
        max_tvd = std::max(max_tvd, std::abs(emp - p[i]));
        const double exp_cnt = p[i] * kTrials;
        const double diff = static_cast<double>(counts[i]) - exp_cnt;
        chi2 += (diff * diff) / exp_cnt;
    }

    std::cout << "Counts: " << counts[0] << " " << counts[1] << " " << counts[2] << " " << counts[3]
              << " | Accepted: " << accepted_trials << "/" << kTrials
              << " | max_tvd=" << max_tvd << " | chi2=" << chi2 << "\n";

    EXPECT_LT(max_tvd, 0.06);
    EXPECT_LT(chi2, 20.0); // df=3; generous guard for N=1000
}

TEST_F(SpeculativeVerifyKernelsTest, VerifySpeculativeStepStochastic_MatchesTargetDistribution_SingleSync) {
    constexpr int32_t kVocab = 4;
    constexpr int32_t kCurK = 1;
    constexpr int32_t kTrials = 10000;

    std::vector<float> h_logits(2 * kVocab, 0.0f);
    h_logits[0] = 0.0f; h_logits[1] = 0.6f; h_logits[2] = 1.2f; h_logits[3] = 0.3f;
    h_logits[4] = 0.2f; h_logits[5] = 0.2f; h_logits[6] = 0.2f; h_logits[7] = 0.2f;

    std::vector<float> h_q = {0.10f, 0.10f, 0.70f, 0.10f};
    const SamplingParams params{1.0f, 1.0f, 0, 42ULL};

    std::vector<double> p(kVocab, 0.0);
    double max_v = -1e30;
    for (int i = 0; i < kVocab; ++i) max_v = std::max(max_v, static_cast<double>(h_logits[i]));
    double sum = 0.0;
    for (int i = 0; i < kVocab; ++i) { p[i] = std::exp(static_cast<double>(h_logits[i]) - max_v); sum += p[i]; }
    for (int i = 0; i < kVocab; ++i) p[i] /= sum;

    cuda::Block<float> d_logits, d_q, d_p_scratch;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_q.assign(h_q, *stream_));
    ASSERT_CUDA_SUCCESS(d_p_scratch.resize_fill(2 * kVocab, 0.0f, *stream_));

    cuda::Block<uint32_t> d_flags;
    ASSERT_CUDA_SUCCESS(d_flags.resize_fill(kCurK, 0U, *stream_));
    cuda::Block<int32_t> d_choices, d_trial_props;
    ASSERT_CUDA_SUCCESS(d_choices.resize_fill(2, 0, *stream_));
    ASSERT_CUDA_SUCCESS(d_trial_props.resize_fill(static_cast<size_t>(kTrials) * kCurK, 0, *stream_));

    cuda::TypedBlock<SpeculativeVerifyResult> d_verify_res;
    ASSERT_CUDA_SUCCESS(d_verify_res.resize(1, *stream_));
    ASSERT_CUDA_SUCCESS(d_verify_res.fill_zero(*stream_));

    cuda::TypedBlock<test_harness::StochasticStatsDevice> d_stats;
    ASSERT_CUDA_SUCCESS(d_stats.resize(1, *stream_));
    ASSERT_CUDA_SUCCESS(d_stats.fill_zero(*stream_));

    ASSERT_CUDA_SUCCESS(test_harness::LaunchStochasticMonteCarloBatch(
        d_logits.data(), d_q.data(), kVocab, kVocab,
        /*is_ngram_draft=*/false, kCurK, kTrials, params,
        /*proposal_seed=*/12345ULL,
        d_trial_props.data(), d_p_scratch.data(), d_flags.data(),
        d_choices.data(), d_verify_res.data(), d_stats.data(), *stream_));

    // Single synchronization for the entire Monte Carlo batch
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<test_harness::StochasticStatsDevice> h_stats;
    ASSERT_CUDA_SUCCESS(d_stats.to_vector(h_stats, *stream_));
    const auto& st = h_stats[0];

    EXPECT_EQ(st.total_trials, static_cast<uint64_t>(kTrials));

    double max_tvd = 0.0;
    double chi2 = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        const double emp = static_cast<double>(st.token_counts[i]) / kTrials;
        max_tvd = std::max(max_tvd, std::abs(emp - p[i]));
        const double exp_cnt = p[i] * kTrials;
        const double diff = static_cast<double>(st.token_counts[i]) - exp_cnt;
        chi2 += (diff * diff) / exp_cnt;
    }

    std::cout << "Counts: " << st.token_counts[0] << " " << st.token_counts[1]
              << " " << st.token_counts[2] << " " << st.token_counts[3]
              << " | Accepted: " << st.accepted_trials << "/" << st.total_trials
              << " | max_tvd=" << max_tvd << " | chi2=" << chi2 << "\n";

    EXPECT_LT(max_tvd, 0.01);
    EXPECT_LT(chi2, 15.0);
}

TEST_F(SpeculativeVerifyKernelsTest, VerifySpeculativeStepStochastic_NgramDiracMatchesTarget_SingleSync) {
    constexpr int32_t kVocab = 4;
    constexpr int32_t kCurK = 1;
    constexpr int32_t kTrials = 10000;

    // Target row 0 (for draft proposal d=0) and row 1 (bonus)
    std::vector<float> h_logits(2 * kVocab, 0.0f);
    h_logits[0] = 0.0f; h_logits[1] = 0.6f; h_logits[2] = 1.2f; h_logits[3] = 0.3f;
    h_logits[4] = 0.2f; h_logits[5] = 0.2f; h_logits[6] = 0.2f; h_logits[7] = 0.2f;

    const SamplingParams params{1.0f, 1.0f, 0, 42ULL};

    // Exact CPU target PMF p for row 0
    std::vector<double> p(kVocab, 0.0);
    double max_v = -1e30;
    for (int i = 0; i < kVocab; ++i) max_v = std::max(max_v, static_cast<double>(h_logits[i]));
    double sum = 0.0;
    for (int i = 0; i < kVocab; ++i) { p[i] = std::exp(static_cast<double>(h_logits[i]) - max_v); sum += p[i]; }
    for (int i = 0; i < kVocab; ++i) p[i] /= sum;

    cuda::Block<float> d_logits, d_p_scratch;
    ASSERT_CUDA_SUCCESS(d_logits.assign(h_logits, *stream_));
    ASSERT_CUDA_SUCCESS(d_p_scratch.resize_fill(2 * kVocab, 0.0f, *stream_));

    cuda::Block<uint32_t> d_flags;
    ASSERT_CUDA_SUCCESS(d_flags.resize_fill(kCurK, 0U, *stream_));
    cuda::Block<int32_t> d_choices;
    ASSERT_CUDA_SUCCESS(d_choices.resize_fill(2, 0, *stream_));

    // Deterministic N-Gram proposal d_0 = 2 for every trial (q = delta_2)
    cuda::Block<int32_t> d_trial_props;
    ASSERT_CUDA_SUCCESS(d_trial_props.resize_fill(static_cast<size_t>(kTrials) * kCurK, 2, *stream_));

    cuda::TypedBlock<SpeculativeVerifyResult> d_verify_res;
    ASSERT_CUDA_SUCCESS(d_verify_res.resize(1, *stream_));
    ASSERT_CUDA_SUCCESS(d_verify_res.fill_zero(*stream_));

    cuda::TypedBlock<test_harness::StochasticStatsDevice> d_stats;
    ASSERT_CUDA_SUCCESS(d_stats.resize(1, *stream_));
    ASSERT_CUDA_SUCCESS(d_stats.fill_zero(*stream_));

    ASSERT_CUDA_SUCCESS(test_harness::LaunchStochasticMonteCarloBatch(
        d_logits.data(),
        /*d_q_probs=*/nullptr,
        kVocab, kVocab,
        /*is_ngram_draft=*/true,
        kCurK, kTrials, params,
        /*proposal_seed=*/0ULL,
        d_trial_props.data(), d_p_scratch.data(), d_flags.data(),
        d_choices.data(), d_verify_res.data(), d_stats.data(), *stream_));

    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream_));

    std::vector<test_harness::StochasticStatsDevice> h_stats;
    ASSERT_CUDA_SUCCESS(d_stats.to_vector(h_stats, *stream_));
    const auto& st = h_stats[0];

    EXPECT_EQ(st.total_trials, static_cast<uint64_t>(kTrials));

    double max_tvd = 0.0;
    double chi2 = 0.0;
    for (int i = 0; i < kVocab; ++i) {
        const double emp = static_cast<double>(st.token_counts[i]) / kTrials;
        max_tvd = std::max(max_tvd, std::abs(emp - p[i]));
        const double exp_cnt = p[i] * kTrials;
        const double diff = static_cast<double>(st.token_counts[i]) - exp_cnt;
        chi2 += (diff * diff) / exp_cnt;
    }

    std::cout << "[N-Gram SingleSync] Counts: " << st.token_counts[0] << " " << st.token_counts[1]
              << " " << st.token_counts[2] << " " << st.token_counts[3]
              << " | Accepted: " << st.accepted_trials << "/" << st.total_trials
              << " | max_tvd=" << max_tvd << " | chi2=" << chi2 << "\n";

    EXPECT_LT(max_tvd, 0.025);
    EXPECT_LT(chi2, 20.0);
}

} // namespace mespdec
