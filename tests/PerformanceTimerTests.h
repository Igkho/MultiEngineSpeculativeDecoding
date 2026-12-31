#pragma once
#include <gtest/gtest.h>
#include <sstream>
#include <thread>

#include "Block.h"
#include "PerformanceTimer.h"
#include "helpers.h"
#include "macros.h"

namespace mespdec {

TEST(PerformanceTimerTest, StopwatchMeasuresWallTime) {
    Stopwatch sw;
    sw.Start();
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    double ms = sw.StopMs();
    double sec = sw.StopSeconds();

    EXPECT_GE(ms, 10.0);
    EXPECT_GE(sec, 0.010);
}

TEST(PerformanceTimerTest, GpuTimerMeasuresAsyncStreamOperations) {
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    GpuTimer timer;
    ASSERT_CUDA_SUCCESS(timer.Initialize());

    cuda::Block<int32_t> dummy;
    ASSERT_CUDA_SUCCESS(dummy.resize(256 * 1024, *stream));

    ASSERT_CUDA_SUCCESS(timer.Start(*stream));
    ASSERT_CUDA_SUCCESS(dummy.fill(123, *stream));
    ASSERT_CUDA_SUCCESS(timer.Stop(*stream));

    float elapsed_ms = -1.0f;
    ASSERT_CUDA_SUCCESS(timer.ElapsedMs(elapsed_ms, true));
    EXPECT_GE(elapsed_ms, 0.0f);
}

TEST(PerformanceTimerTest, GenerationResultFormatsTelemetryReport) {
    GenerationResult res;
    res.mode_label = "SPECULATIVE (qwen2.5-coder-0.5b-int8-wo Draft + qwen2.5-coder-7b-int4-gptq Target)";
    res.used_gpu_verify = true;
    res.prompt_tokens_count = 33;
    res.output_tokens = {1, 2, 3, 4, 5, 6};
    res.elapsed_seconds = 0.030;
    res.tokens_per_sec = 200.0;
    res.decode_tokens_per_sec = 210.0;
    res.ms_per_token = 5.0;
    res.ms_per_step = 25.0;
    res.prefill_ms = 5.0;
    res.decode_ms = 25.0;
    res.draft_forward_ms = 12.0;
    res.target_forward_ms = 12.5;
    res.sample_d2h_ms = 0.5;
    res.total_steps = 1;
    res.draft_k = 5;
    res.drafted_tokens = 5;
    res.accepted_tokens = 5;
    res.acceptance_rate_pct = 100.0;
    res.tokens_per_step = 6.0;
    res.acceptance_histogram = {0, 0, 0, 0, 0, 1};

    std::stringstream ss;
    res.PrintReport(ss, 100.0);
    std::string report = ss.str();

    EXPECT_NE(report.find("qwen2.5-coder-7b-int4-gptq"), std::string::npos);
    EXPECT_NE(report.find("GPU Single-Sync Pipeline"), std::string::npos);
    EXPECT_NE(report.find("Speedup vs Target-Only:  2.00x"), std::string::npos);
    EXPECT_NE(report.find("[5 accepted]:    1 steps (100.00%)"), std::string::npos);
}

// Verifies ElapsedMs(sync_event=true) safely waits on an in-flight stream.
TEST(PerformanceTimerTest, GpuTimerElapsedMsWithSyncEventWaitsForStream) {
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    GpuTimer timer;
    ASSERT_CUDA_SUCCESS(timer.Initialize());

    cuda::Block<int32_t> dummy;
    ASSERT_CUDA_SUCCESS(dummy.resize(1024 * 1024, *stream));

    ASSERT_CUDA_SUCCESS(timer.Start(*stream));
    ASSERT_CUDA_SUCCESS(dummy.fill(7, *stream));
    ASSERT_CUDA_SUCCESS(timer.Stop(*stream));

    // Deliberately omit cudaStreamSynchronize(*stream) before ElapsedMs(..., true).
    float elapsed_ms = -1.0f;
    ASSERT_CUDA_SUCCESS(timer.ElapsedMs(elapsed_ms, /*sync_event=*/true));
    EXPECT_GE(elapsed_ms, 0.0f);
}

} // namespace mespdec
