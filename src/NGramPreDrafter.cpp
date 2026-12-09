#include "NGramPreDrafter.h"

#include <algorithm>
#include <cstring>

namespace mespdec {

void NGramPreDrafter::Reset(const std::vector<int32_t>& prompt_tokens,
                            int32_t initial_draft_kv_len) {
    history_.clear();
    history_.reserve(4096);
    history_.insert(history_.end(), prompt_tokens.begin(), prompt_tokens.end());
    draft_kv_len_ = initial_draft_kv_len;
}

void NGramPreDrafter::AppendVerifiedToken(int32_t token_id) {
    history_.push_back(token_id);
}

int32_t NGramPreDrafter::TryDraft(int32_t max_k, int32_t* out_proposals) const noexcept {
    if (!cfg_.enabled || max_k <= 0 || out_proposals == nullptr) {
        return 0;
    }

    const int32_t seq_len = static_cast<int32_t>(history_.size());
    const int32_t min_n = std::max(1, cfg_.min_ngram);
    const int32_t max_n = std::max(min_n, cfg_.max_ngram);

    if (seq_len <= min_n) {
        return 0;
    }

    const int32_t* data = history_.data();

    // Try longer N-grams first (higher precision), falling back to shorter N-grams
    for (int32_t n = std::min(max_n, seq_len - 1); n >= min_n; --n) {
        const int32_t* pattern = data + (seq_len - n);
        const int32_t pattern_first = pattern[0];

        // Search backwards from most recent history so local code context is prioritized.
        // Candidate match at i has continuation starting at (i + n).
        for (int32_t i = seq_len - n - 1; i >= 0; --i) {
            if (data[i] != pattern_first) {
                continue;
            }
            bool match = true;
            for (int32_t j = 1; j < n; ++j) {
                if (data[i + j] != pattern[j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                const int32_t cont_start = i + n;
                const int32_t max_avail = seq_len - cont_start;
                const int32_t count = std::min(max_k, max_avail);
                if (count > 0) {
                    for (int32_t k = 0; k < count; ++k) {
                        out_proposals[k] = data[cont_start + k];
                    }
                    return count;
                }
            }
        }
    }

    return 0;
}

int32_t NGramPreDrafter::ConsumeDraftCatchupSlice(int32_t verified_kv_len,
                                                  std::vector<int32_t>& out_catchup_tokens) {
    // Full history currently holds (verified_kv_len + 1) tokens:
    // indices [0 .. verified_kv_len - 1] are in Target's KV cache, and history_[verified_kv_len] is bonus_token.
    const int32_t target_cursor = verified_kv_len + 1;
    const int32_t hist_len = static_cast<int32_t>(history_.size());
    const int32_t end_idx = std::min(target_cursor, hist_len);
    const int32_t start_idx = std::clamp(draft_kv_len_, 0, std::max(0, end_idx - 1));

    out_catchup_tokens.assign(history_.begin() + start_idx, history_.begin() + end_idx);
    const int32_t past_kv_for_call = start_idx;
    draft_kv_len_ = end_idx;
    return past_kv_for_call;
}

} // namespace mespdec
