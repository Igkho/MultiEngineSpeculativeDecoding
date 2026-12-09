#pragma once

#include <cstdint>
#include <vector>

#include "VerificationKernels.h"
#include "helpers.h"

namespace mespdec {

// Configuration for the CPU Prompt-Lookup / N-Gram Pre-Drafter
struct NGramConfig {
    bool enabled = false;
    int32_t min_ngram = 3; // Minimum matching suffix length (require at least a 3-token suffix match to override the 0.5B neural drafter)
    int32_t max_ngram = 4; // Maximum matching suffix length tried first (e.g. 4 tokens)
};

// Zero-Allocation CPU N-Gram Pre-Drafter and Generalized M-Token Draft KV Catch-up Manager.
// 1) Searches full sequence history (prompt + output_tokens) in L1 cache (~0.5 us) for
//    a matching trailing N-gram to propose up to cur_k tokens without running the Draft GPU engine.
// 2) Tracks the Draft engine's actual KV cache cursor (draft_kv_len_) across skipped N-gram steps
//    and full-acceptance neural steps, building the exact M-token fused catch-up slice when needed.
class NGramPreDrafter {
public:
    NGramPreDrafter() = default;
    explicit NGramPreDrafter(const NGramConfig& cfg) : cfg_(cfg) {}
    ~NGramPreDrafter() = default;

    void SetConfig(const NGramConfig& cfg) noexcept { cfg_ = cfg; }
    const NGramConfig& GetConfig() const noexcept { return cfg_; }

    // Initializes sequence history with prompt_tokens and sets initial Draft KV cursor.
    void Reset(const std::vector<int32_t>& prompt_tokens, int32_t initial_draft_kv_len);

    // Appends a newly verified/accepted token (or bonus token) to the full sequence history.
    void AppendVerifiedToken(int32_t token_id);

    // Attempts to draft up to max_k tokens by matching the trailing suffix of length
    // n in [max_ngram .. min_ngram] against earlier occurrences in history_.
    // Writes drafted tokens directly to out_proposals[0 .. drafted-1] and returns the count (0 on miss).
    int32_t TryDraft(int32_t max_k, int32_t* out_proposals) const noexcept;

    // Builds the M-token input slice needed to bring the Draft engine's KV cache from
    // draft_kv_len_ up to (verified_kv_len + 1) on step d = 0 of neural drafting.
    // Returns the past_kv_len to pass to draft_session_->Forward(out_catchup_tokens, past_kv_len, ...),
    // and advances draft_kv_len_ to verified_kv_len + 1.
    int32_t ConsumeDraftCatchupSlice(int32_t verified_kv_len,
                                     std::vector<int32_t>& out_catchup_tokens);

    // Advances the Draft KV cache cursor by delta (e.g. +1 for each subsequent 1-token neural draft step d=1..K-1)
    void AdvanceDraftKvCursor(int32_t delta) noexcept { draft_kv_len_ += delta; }

    // Rewinds/clamps the Draft KV cache cursor to verified_kv_len at the end of a speculative step
    // if the Draft engine ran ahead of verified_kv_len (i.e. when < K neural tokens were accepted).
    void ReconcileDraftKvCursor(int32_t verified_kv_len) noexcept {
        if (draft_kv_len_ > verified_kv_len) {
            draft_kv_len_ = verified_kv_len;
        }
    }

    int32_t GetDraftKvCursor() const noexcept { return draft_kv_len_; }
    const std::vector<int32_t>& GetHistory() const noexcept { return history_; }

private:
    NGramConfig cfg_{};
    std::vector<int32_t> history_;
    int32_t draft_kv_len_ = 0;
};

} // namespace mespdec
