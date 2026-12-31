#pragma once
#include <gtest/gtest.h>
#include <sstream>
#include <vector>

#include "SpeculativeEngine.h"
#include "macros.h"

namespace mespdec {

TEST(SpeculativeEngineTest, RejectsUninitializedSessionCleanly) {
    SpeculativeEngine engine;
    GenerationResult res;
    SamplingParams sampling{0.8f, 0.9f, 20, 42ULL};

    cuda::CudaError err = engine.RunSpeculative(
        {151644, 8948, 198}, /*max_new_tokens=*/8, /*draft_k=*/4,
        res, /*stop_on_eos=*/false, /*use_gpu_verify=*/false,
        NGramConfig{}, sampling);

    EXPECT_TRUE(cuda::CudaError::IsFailure(err));
}

TEST(SpeculativeEngineTest, CpuStochasticFallbackSetsTelemetryAndReproducesWithSeed) {
    if (!g_draft_engine_available || !g_target_engine_available) {
        GTEST_SKIP() << "Draft and Target engines required for CPU stochastic speculative test.";
    }

    SpeculativeEngine engine;
    ASSERT_CUDA_SUCCESS(engine.Initialize(
        g_test_target_engine_path, g_test_draft_engine_path, g_test_plugin_so_path));

    const std::vector<int32_t> prompt = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198};
    const SamplingParams sampling{/*temperature=*/0.8f, /*top_p=*/0.95f, /*top_k=*/40, /*seed=*/777ULL};

    GenerationResult run_a, run_b;
    ASSERT_CUDA_SUCCESS(engine.RunSpeculative(
        prompt, /*max_new_tokens=*/16, /*draft_k=*/3,
        run_a, /*stop_on_eos=*/false, /*use_gpu_verify=*/false,
        NGramConfig{}, sampling));
    ASSERT_CUDA_SUCCESS(engine.RunSpeculative(
        prompt, /*max_new_tokens=*/16, /*draft_k=*/3,
        run_b, /*stop_on_eos=*/false, /*use_gpu_verify=*/false,
        NGramConfig{}, sampling));

    EXPECT_FALSE(run_a.used_gpu_verify);
    EXPECT_TRUE(run_a.used_stochastic_cpu_fallback);
    EXPECT_EQ(run_a.output_tokens, run_b.output_tokens);

    std::ostringstream report;
    run_a.PrintReport(report);
    EXPECT_NE(report.str().find("Stochastic CPU fallback active"), std::string::npos);
}

// Verifies GPU stochastic speculative run sets telemetry & reproduces with seed.
TEST(SpeculativeEngineTest, GpuStochasticSpeculativeSetsTelemetryAndReproducesWithSeed) {
    if (!g_draft_engine_available || !g_target_engine_available) {
        GTEST_SKIP() << "Draft and Target engines required for GPU stochastic speculative test.";
    }

    SpeculativeEngine engine;
    ASSERT_CUDA_SUCCESS(engine.Initialize(
        g_test_target_engine_path, g_test_draft_engine_path, g_test_plugin_so_path));

    const std::vector<int32_t> prompt = {
        151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198
    };
    const SamplingParams sampling{
        /*temperature=*/0.7f, /*top_p=*/0.8f, /*top_k=*/20, /*seed=*/777ULL
    };

    GenerationResult run_a, run_b;
    ASSERT_CUDA_SUCCESS(engine.RunSpeculative(
        prompt, /*max_new_tokens=*/16, /*draft_k=*/3,
        run_a, /*stop_on_eos=*/false, /*use_gpu_verify=*/true,
        NGramConfig{}, sampling));
    ASSERT_CUDA_SUCCESS(engine.RunSpeculative(
        prompt, /*max_new_tokens=*/16, /*draft_k=*/3,
        run_b, /*stop_on_eos=*/false, /*use_gpu_verify=*/true,
        NGramConfig{}, sampling));

    EXPECT_TRUE(run_a.used_gpu_verify);
    EXPECT_FALSE(run_a.used_stochastic_cpu_fallback);
    EXPECT_EQ(run_a.output_tokens, run_b.output_tokens);
}

} // namespace mespdec
