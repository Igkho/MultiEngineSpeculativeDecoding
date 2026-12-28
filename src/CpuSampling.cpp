#include "CpuSampling.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace mespdec {

// Host implementation matching GPU filtering order.
CpuFilteredDist ComputeCpuFilteredProbs(const float* logits_row,
                                        int32_t vocab_size,
                                        const SamplingParams& params) {
    CpuFilteredDist out{};
    if (logits_row == nullptr || vocab_size <= 0) {
        return out;
    }

    out.probs.assign(static_cast<size_t>(vocab_size), 0.0);
    const float inv_temp = (params.temperature > 0.0f) ? (1.0f / params.temperature) : 1.0f;
    const float top_p = (params.top_p <= 0.0f || params.top_p > 1.0f) ? 1.0f : params.top_p;

    float max_scaled = -1e30f;
    out.argmax = 0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        const float v = std::isfinite(logits_row[i]) ? (logits_row[i] * inv_temp) : -1e30f;
        if (v > max_scaled || (v == max_scaled && i < out.argmax)) {
            max_scaled = v;
            out.argmax = i;
        }
    }

    std::vector<uint8_t> keep(static_cast<size_t>(vocab_size), 1U);
    if (params.top_k > 0 && params.top_k < vocab_size) {
        std::vector<int32_t> idx(static_cast<size_t>(vocab_size));
        std::iota(idx.begin(), idx.end(), 0);
        std::nth_element(idx.begin(), idx.begin() + params.top_k, idx.end(),
                         [&](int32_t a, int32_t b) {
                             const float sa = std::isfinite(logits_row[a]) ? logits_row[a] * inv_temp : -1e30f;
                             const float sb = std::isfinite(logits_row[b]) ? logits_row[b] * inv_temp : -1e30f;
                             return (sa != sb) ? (sa > sb) : (a < b);
                         });
        std::fill(keep.begin(), keep.end(), 0U);
        for (int32_t k = 0; k < params.top_k; ++k) {
            keep[static_cast<size_t>(idx[k])] = 1U;
        }
    }

    double sum_exp = 0.0;
    for (int32_t i = 0; i < vocab_size; ++i) {
        if (!keep[static_cast<size_t>(i)]) {
            continue;
        }
        const float v = std::isfinite(logits_row[i]) ? (logits_row[i] * inv_temp) : -1e30f;
        const double e = std::exp(static_cast<double>(v - max_scaled));
        out.probs[static_cast<size_t>(i)] = e;
        sum_exp += e;
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        std::fill(out.probs.begin(), out.probs.end(), 0.0);
        out.probs[static_cast<size_t>(out.argmax)] = 1.0;
        return out;
    }
    for (double& v : out.probs) {
        v /= sum_exp;
    }

    if (top_p < 1.0f) {
        std::vector<int32_t> order(static_cast<size_t>(vocab_size));
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            return (out.probs[a] != out.probs[b]) ? (out.probs[a] > out.probs[b]) : (a < b);
        });

        double cum = 0.0;
        size_t cut = 0;
        for (; cut < order.size(); ++cut) {
            cum += out.probs[static_cast<size_t>(order[cut])];
            if (cum >= static_cast<double>(top_p)) {
                ++cut;
                break;
            }
        }

        std::vector<uint8_t> nkeep(static_cast<size_t>(vocab_size), 0U);
        for (size_t i = 0; i < cut; ++i) {
            nkeep[static_cast<size_t>(order[i])] = 1U;
        }
        nkeep[static_cast<size_t>(out.argmax)] = 1U;

        double rsum = 0.0;
        for (int32_t i = 0; i < vocab_size; ++i) {
            if (!nkeep[static_cast<size_t>(i)]) {
                out.probs[static_cast<size_t>(i)] = 0.0;
            }
            rsum += out.probs[static_cast<size_t>(i)];
        }
        if (rsum > 0.0 && std::isfinite(rsum)) {
            for (double& v : out.probs) {
                v /= rsum;
            }
        } else {
            std::fill(out.probs.begin(), out.probs.end(), 0.0);
            out.probs[static_cast<size_t>(out.argmax)] = 1.0;
        }
    }

    return out;
}

// Shared residual distribution builder for neural and N-Gram speculative fallback.
bool ComputeCpuResidualProbs(const std::vector<double>& p_row,
                             const std::vector<double>* q_row,
                             bool is_ngram_draft,
                             int32_t rejected_token,
                             std::vector<double>& out_residual) {
    const size_t n = p_row.size();
    out_residual.assign(n, 0.0);
    double rsum = 0.0;

    for (size_t i = 0; i < n; ++i) {
        double w = p_row[i];
        if (is_ngram_draft) {
            w = (static_cast<int32_t>(i) == rejected_token) ? 0.0 : w;
        } else if (q_row != nullptr && i < q_row->size()) {
            w = std::max(0.0, w - (*q_row)[i]);
        }
        out_residual[i] = w;
        rsum += w;
    }

    if (!(rsum > 1e-7) || !std::isfinite(rsum)) {
        return false;
    }
    for (double& w : out_residual) {
        w /= rsum;
    }
    return true;
}

// Shared Philox4x32-10 inverse-CDF draw on host vectors.
int32_t SampleFromProbsPhilox(const std::vector<double>& probs,
                              uint64_t seed,
                              uint64_t step_counter,
                              int32_t row_idx,
                              uint32_t sub_idx,
                              int32_t fallback_idx) {
    if (probs.empty()) {
        return fallback_idx;
    }
    Philox4x32State rng = Philox4x32::MakeState(seed, step_counter, row_idx, sub_idx);
    const double u = static_cast<double>(Philox4x32::Uniform01(rng));
    double cdf = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        cdf += probs[i];
        if (u <= cdf) {
            return static_cast<int32_t>(i);
        }
    }
    return fallback_idx;
}

} // namespace mespdec
