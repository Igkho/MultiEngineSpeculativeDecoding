#pragma once

#include <chrono>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>
#include "helpers.h"
#include "SamplingParams.h"

namespace mespdec {

// Lightweight CPU wall-clock stopwatch
class Stopwatch {
public:
    void Start() noexcept {
        start_ = std::chrono::steady_clock::now();
    }

    double StopMs() const noexcept {
        auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

    double StopSeconds() const noexcept {
        auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double>(end - start_).count();
    }

private:
    std::chrono::time_point<std::chrono::steady_clock> start_;
};

// Asynchronous GPU stream timer using CUDA events (cudaEventDefault for timing)
// Allows recording start/stop timestamps on a stream without host synchronization,
// and querying elapsed milliseconds after the single end-of-step stream sync.
class GpuTimer {
public:
    GpuTimer() = default;
    ~GpuTimer() = default;

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    GpuTimer(GpuTimer&&) noexcept = default;
    GpuTimer& operator=(GpuTimer&&) noexcept = default;

    cuda::CudaError Initialize();
    cuda::CudaError Start(cudaStream_t stream);
    cuda::CudaError Stop(cudaStream_t stream);

    // Computes elapsed time in ms between Start() and Stop().
    // Set sync_event=false if the stream has already been synchronized.
    cuda::CudaError ElapsedMs(float& out_ms, bool sync_event = false) const;

private:
    std::unique_ptr<cuda::CudaEvent> start_evt_;
    std::unique_ptr<cuda::CudaEvent> stop_evt_;
};

// Telemetry returned by any of the 3 generation modes
struct GenerationResult {
    std::string mode_label;
    bool used_gpu_verify = false;
    bool used_stochastic_cpu_fallback = false;
    int32_t prompt_tokens_count = 0;
    std::vector<int32_t> output_tokens;

    // Overall timing & throughput
    double elapsed_seconds = 0.0;
    double tokens_per_sec = 0.0;
    double decode_tokens_per_sec = 0.0;
    double ms_per_token = 0.0;
    double ms_per_step = 0.0;

    // Stage breakdown (in milliseconds)
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    double draft_forward_ms = 0.0;
    double target_forward_ms = 0.0;
    double draft_catchup_ms = 0.0;
    double sample_d2h_ms = 0.0;

    // Speculative decoding characteristics
    int32_t total_steps = 0;
    int32_t draft_k = 0;
    int32_t drafted_tokens = 0;
    int32_t accepted_tokens = 0;
    int32_t ngram_steps = 0;
    int32_t ngram_drafted_tokens = 0;
    int32_t ngram_accepted_tokens = 0;
    double ngram_lookup_ms = 0.0;
    double acceptance_rate_pct = 0.0;
    double tokens_per_step = 0.0;
    std::vector<int32_t> acceptance_histogram;

    // Prints a formatted telemetry report to any ostream (std::cout or file)
    void PrintReport(std::ostream& os, double baseline_tok_per_sec = 0.0) const;
};

} // namespace mespdec
