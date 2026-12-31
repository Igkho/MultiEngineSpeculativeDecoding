#pragma once

#include <cstdint>
#include "helpers.h"

namespace mespdec {

// Unified sampling configuration for greedy and stochastic GPU decoding.
// When IsGreedy() is true, callers keep the legacy ArgMax fast path bit-exact.
// Filtering order (when stochastic): 1) top_k (if > 0), 2) top_p (if < 1.0f), then renormalize.
struct SamplingParams {
    float temperature = 0.0f; // <= 0.0f selects greedy ArgMax
    float top_p = 1.0f;       // Reserved for Phase 2 nucleus truncation; validated in CLI
    int32_t top_k = 0;        // 1 selects greedy ArgMax; >1 reserved for Phase 2
    uint64_t seed = 42;       // Deterministic Philox4x32 RNG seed

    bool CUDA_HD IsGreedy() const noexcept {
        return temperature <= 0.0f || top_k == 1;
    }

    static SamplingParams Greedy(uint64_t seed = 42ULL) noexcept {
        return SamplingParams{0.0f, 1.0f, 1, seed};
    }
};

}
