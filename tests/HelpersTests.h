#pragma once
#include <gtest/gtest.h>
#include <atomic>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "helpers.h"
#include "macros.h"

namespace mespdec {

// --- 1. CudaError Tests ---

TEST(CudaErrorTest, SuccessDoesNotReportFailure) {
    cuda::CudaError err;
    EXPECT_FALSE(cuda::CudaError::IsFailure(err));
    EXPECT_EQ(err.Text(), "No GPU errors");
}

TEST(CudaErrorTest, ReportsCudaFailure) {
    cudaError_t raw_err = cudaErrorMemoryAllocation;
    cuda::CudaError err("TestLocation", raw_err);

    EXPECT_TRUE(cuda::CudaError::IsFailure(err));
    EXPECT_NE(err.Text().find("TestLocation"), std::string::npos);
    EXPECT_NE(err.Text().find("out of memory"), std::string::npos);
}

TEST(CudaErrorTest, ErrorChaining) {
    cuda::CudaError root("Root", cudaErrorInitializationError);
    cuda::CudaError chained("Chain", root);

    EXPECT_TRUE(cuda::CudaError::IsFailure(chained));
    std::string text = chained.Text();
    EXPECT_NE(text.find("Root"), std::string::npos);
    EXPECT_NE(text.find("Chain"), std::string::npos);
    EXPECT_NE(text.find("initialization error"), std::string::npos);
}

TEST(CudaErrorTest, ReportsStringFailure) {
    std::string msg = "Logical failure occurred";
    cuda::CudaError err("TestLoc", msg);

    EXPECT_TRUE(cuda::CudaError::IsFailure(err));
    EXPECT_NE(err.Text().find(msg), std::string::npos);
}

TEST(CudaErrorTest, StringFailureLogic) {
    std::string err_msg = "Pipeline Context Poisoned";
    std::string empty_msg = "";

    EXPECT_TRUE(cuda::CudaError::IsFailure(err_msg));
    EXPECT_FALSE(cuda::CudaError::IsFailure(empty_msg));
    EXPECT_EQ(std::string(cuda::CudaError::GetErrorString(err_msg)), err_msg);
}

// --- 2. CudaStream Tests ---

TEST(CudaStreamTest, CreateUniquePtr) {
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream));
    ASSERT_NE(stream, nullptr);
    EXPECT_NE(static_cast<cudaStream_t>(*stream), nullptr);
}

TEST(CudaStreamTest, CreateSharedPtr) {
    std::shared_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream));
    ASSERT_NE(stream, nullptr);
    EXPECT_NE(static_cast<cudaStream_t>(*stream), nullptr);
}

TEST(CudaStreamTest, CreateWithFlags) {
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));
    ASSERT_NE(stream, nullptr);
    EXPECT_EQ(cudaStreamQuery(*stream), cudaSuccess);
}

TEST(CudaStreamTest, MoveSemantics) {
    std::unique_ptr<cuda::CudaStream> stream1;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream1));
    cudaStream_t raw1 = *stream1;

    cuda::CudaStream stream2(std::move(*stream1));
    EXPECT_EQ(static_cast<cudaStream_t>(stream2), raw1);
    EXPECT_EQ(static_cast<cudaStream_t>(*stream1), nullptr);
}

TEST(CudaStreamTest, MoveAssignment) {
    std::unique_ptr<cuda::CudaStream> s1, s2;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(s1));
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(s2));

    cudaStream_t handle1 = *s1;
    *s2 = std::move(*s1);

    EXPECT_EQ(static_cast<cudaStream_t>(*s2), handle1);
    EXPECT_EQ(static_cast<cudaStream_t>(*s1), nullptr);
    EXPECT_EQ(cudaStreamQuery(*s2), cudaSuccess);
}

// --- 3. CudaEvent Tests ---

TEST(CudaEventTest, CreateUniquePtr) {
    std::unique_ptr<cuda::CudaEvent> event;
    ASSERT_CUDA_SUCCESS(cuda::CudaEvent::Create(event));
    ASSERT_NE(event, nullptr);
    EXPECT_NE(static_cast<cudaEvent_t>(*event), nullptr);
}

TEST(CudaEventTest, CreateSharedPtr) {
    std::shared_ptr<cuda::CudaEvent> event;
    ASSERT_CUDA_SUCCESS(cuda::CudaEvent::Create(event));
    ASSERT_NE(event, nullptr);
    EXPECT_NE(static_cast<cudaEvent_t>(*event), nullptr);
}

TEST(CudaEventTest, MoveConstructorAndAssignment) {
    std::unique_ptr<cuda::CudaEvent> e1, e2;
    ASSERT_CUDA_SUCCESS(cuda::CudaEvent::Create(e1));
    ASSERT_CUDA_SUCCESS(cuda::CudaEvent::Create(e2));
    cudaEvent_t raw1 = *e1;

    *e2 = std::move(*e1);
    EXPECT_EQ(static_cast<cudaEvent_t>(*e2), raw1);
    EXPECT_EQ(static_cast<cudaEvent_t>(*e1), nullptr);

    cudaError_t status = cudaEventQuery(*e2);
    EXPECT_TRUE(status == cudaSuccess || status == cudaErrorNotReady);
}

// --- 4. KernelGrid & Macro Tests ---

TEST(KernelGridTest, Calculate1DAnd2D) {
    cuda::KernelGrid grid1d(1000, 256);
    EXPECT_EQ(grid1d.bsize().x, 256u);
    EXPECT_EQ(grid1d.gsize().x, 4u);

    cuda::KernelGrid grid2d(dim3(100, 100), dim3(10, 10));
    EXPECT_EQ(grid2d.gsize().x, 10u);
    EXPECT_EQ(grid2d.gsize().y, 10u);
}

TEST(KernelGridTest, HandlesZeroAndBoundaryConditions) {
    cuda::KernelGrid grid_zero(0, 256);
    EXPECT_EQ(grid_zero.gsize().x, 1u);

    dim3 over_limit(1, 65536, 1);
    dim3 block(1, 1, 1);
    EXPECT_THROW({ cuda::KernelGrid grid(over_limit, block); }, std::runtime_error);
}

TEST(HelpersTest, MacroControlFlow) {
    auto dummy_func = [](bool force_fail) -> cuda::CudaError {
        cudaError_t test_err = force_fail ? cudaErrorInvalidValue : cudaSuccess;
        CUDA_TRY(test_err);
        CUDA_GENERAL_ERROR("Reached End");
    };

    cuda::CudaError err_success = dummy_func(false);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_success));
    EXPECT_NE(err_success.Text().find("Reached End"), std::string::npos);

    cuda::CudaError err_fail = dummy_func(true);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err_fail));
    EXPECT_EQ(err_fail.Text().find("Reached End"), std::string::npos);
}

TEST(HelpersTest, Concurrency_MultithreadedStreamAndEventCreation) {
    const int num_threads = 8;
    const int iters = 25;
    std::vector<std::thread> workers;
    std::atomic<int> success_count{0};

    for (int t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < iters; ++i) {
                std::unique_ptr<cuda::CudaStream> stream;
                std::unique_ptr<cuda::CudaEvent> event;
                if (!cuda::CudaError::IsFailure(cuda::CudaStream::Create(stream, cudaStreamNonBlocking)) &&
                    !cuda::CudaError::IsFailure(cuda::CudaEvent::Create(event, cudaEventDisableTiming))) {
                    if (cudaStreamQuery(*stream) == cudaSuccess) {
                        success_count++;
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();
    EXPECT_EQ(success_count.load(), num_threads * iters);
}

} // namespace mespdec
