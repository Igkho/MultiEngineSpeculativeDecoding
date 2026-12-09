#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <vector>

#include "NGramPreDrafter.h"
#include "VerificationKernels.h"
#include "helpers.h"

namespace mespdec {

class NGramPreDrafterTest : public ::testing::Test {
protected:
    void SetUp() override { cudaGetLastError(); }
    void TearDown() override { cudaGetLastError(); }
};

TEST_F(NGramPreDrafterTest, ReturnsZeroWhenDisabledOrSequenceTooShort) {
    NGramConfig cfg{false, 2, 3};
    NGramPreDrafter drafter(cfg);
    drafter.Reset({10, 20, 30, 10, 20}, 5);

    int32_t proposals[6] = {0};
    EXPECT_EQ(drafter.TryDraft(5, proposals), 0) << "Must return 0 when disabled";

    cfg.enabled = true;
    drafter.SetConfig(cfg);
    drafter.Reset({10, 20}, 2);
    EXPECT_EQ(drafter.TryDraft(5, proposals), 0) << "Must return 0 when history <= min_ngram";
}

TEST_F(NGramPreDrafterTest, PrefersLonger3GramMatchOver2GramAndPrioritizesMostRecent) {
    NGramConfig cfg{true, 2, 3};
    NGramPreDrafter drafter(cfg);

    // History:
    // Indices 0..4:  [10, 20, 30, 111, 222]  (3-gram [10,20,30] followed by [111, 222])
    // Indices 5..8:  [99, 20, 30, 888]       (2-gram [20,30] followed by [888])
    // Indices 9..11: [10, 20, 30]            (current trailing suffix is [10, 20, 30])
    std::vector<int32_t> prompt = {10, 20, 30, 111, 222, 99, 20, 30, 888, 10, 20};
    drafter.Reset(prompt, static_cast<int32_t>(prompt.size()));
    drafter.AppendVerifiedToken(30);

    int32_t proposals[4] = {0};
    int32_t drafted = drafter.TryDraft(4, proposals);

    ASSERT_EQ(drafted, 4);
    // Must match the 3-gram [10, 20, 30] at index 0 rather than the 2-gram [20, 30] at index 6
    EXPECT_EQ(proposals[0], 111);
    EXPECT_EQ(proposals[1], 222);
    EXPECT_EQ(proposals[2], 99);
    EXPECT_EQ(proposals[3], 20);
}

TEST_F(NGramPreDrafterTest, FallsBackTo2GramWhen3GramMissesAndPrioritizesLatest2Gram) {
    NGramConfig cfg{true, 2, 3};
    NGramPreDrafter drafter(cfg);

    // Earlier 2-gram [40, 50] -> [1, 2]
    // Later 2-gram   [40, 50] -> [7, 8, 9]
    // Current suffix [99, 40, 50] (no 3-gram match for [99, 40, 50], so falls back to 2-gram [40, 50])
    std::vector<int32_t> prompt = {10, 40, 50, 1, 2, 20, 40, 50, 7, 8, 9, 99, 40};
    drafter.Reset(prompt, static_cast<int32_t>(prompt.size()));
    drafter.AppendVerifiedToken(50);

    int32_t proposals[3] = {0};
    int32_t drafted = drafter.TryDraft(3, proposals);

    ASSERT_EQ(drafted, 3);
    EXPECT_EQ(proposals[0], 7);
    EXPECT_EQ(proposals[1], 8);
    EXPECT_EQ(proposals[2], 9);
}

TEST_F(NGramPreDrafterTest, GeneralizedMTokenDraftKvCatchupAcrossSkippedAndFullAcceptedSteps) {
    NGramPreDrafter drafter({true, 2, 3});
    // Prompt of length 4: [1, 2, 3, 4], bonus token = 5 (verified_kv_len = 4)
    drafter.Reset({1, 2, 3, 4}, /*initial_draft_kv_len=*/4);
    drafter.AppendVerifiedToken(5);

    std::vector<int32_t> catchup;

    // Case 1: Normal step 1 (M = 1 token: [5] at past_kv_len = 4)
    int32_t past_kv = drafter.ConsumeDraftCatchupSlice(/*verified_kv_len=*/4, catchup);
    EXPECT_EQ(past_kv, 4);
    EXPECT_EQ(catchup, (std::vector<int32_t>{5}));
    EXPECT_EQ(drafter.GetDraftKvCursor(), 5);

    // Simulate 2 more neural draft steps (d=1, d=2 -> K=3 total), advancing Draft KV to 7
    drafter.AdvanceDraftKvCursor(2);
    EXPECT_EQ(drafter.GetDraftKvCursor(), 7);

    // Suppose all K=3 neural draft tokens [6, 7, 8] were accepted + bonus token 9!
    // Target verified_kv_len is now 4 + (1 + 3) = 8, and history has 9 tokens.
    // Meanwhile Draft KV cursor is at 7 (missed token 8 and bonus token 9 -> M = 2 tokens!).
    drafter.AppendVerifiedToken(6);
    drafter.AppendVerifiedToken(7);
    drafter.AppendVerifiedToken(8);
    drafter.AppendVerifiedToken(9);
    drafter.ReconcileDraftKvCursor(/*verified_kv_len=*/8);
    EXPECT_EQ(drafter.GetDraftKvCursor(), 7);

    // Case 2: Next step is an N-Gram HIT that gets 3 tokens [10, 11, 12] accepted + bonus token 13!
    // Draft engine was completely bypassed! Target verified_kv_len is now 8 + 4 = 12.
    // Draft KV cursor is STILL at 7!
    drafter.AppendVerifiedToken(10);
    drafter.AppendVerifiedToken(11);
    drafter.AppendVerifiedToken(12);
    drafter.AppendVerifiedToken(13);
    drafter.ReconcileDraftKvCursor(/*verified_kv_len=*/12);
    EXPECT_EQ(drafter.GetDraftKvCursor(), 7);

    // Case 3: Subsequent step is an N-Gram MISS -> Draft engine must catch up M = 6 tokens
    // ([8, 9, 10, 11, 12, 13]) starting at past_kv_len = 7 in a single Chunked Context pass!
    int32_t catchup_past_kv = drafter.ConsumeDraftCatchupSlice(/*verified_kv_len=*/12, catchup);
    EXPECT_EQ(catchup_past_kv, 7);
    EXPECT_EQ(catchup, (std::vector<int32_t>{8, 9, 10, 11, 12, 13}));
    EXPECT_EQ(drafter.GetDraftKvCursor(), 13);
}

} // namespace mespdec