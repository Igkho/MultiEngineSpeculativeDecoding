#pragma once

#include <cstdint>
#include <vector>

#include "PhiloxRng.h"
#include "SamplingParams.h"

namespace mespdec {

// Value-type result of temperature -> top_k -> softmax -> top_p -> renorm.
struct CpuFilteredDist {
    std::vector<double> probs;
    int32_t argmax = 0;
};

// Computes filtered host probability distribution and deterministic argmax.
CpuFilteredDist ComputeCpuFilteredProbs(const float* logits_row,
                                        int32_t vocab_size,
                                        const SamplingParams& params);

// Builds renormalized residual w(x) = max(0, p(x) - q(x)) (or Dirac-delta N-Gram mask).
// Returns true if residual mass is usable (> 1e-7), false if caller should fall back to p_row.
bool ComputeCpuResidualProbs(const std::vector<double>& p_row,
                             const std::vector<double>* q_row,
                             bool is_ngram_draft,
                             int32_t rejected_token,
                             std::vector<double>& out_residual);

// Samples a token index from a host PMF using Philox4x32-10 inverse-CDF.
int32_t SampleFromProbsPhilox(const std::vector<double>& probs,
                              uint64_t seed,
                              uint64_t step_counter,
                              int32_t row_idx,
                              uint32_t sub_idx,
                              int32_t fallback_idx);

} // namespace mespdec
