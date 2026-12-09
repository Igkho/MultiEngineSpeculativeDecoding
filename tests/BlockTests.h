#pragma once
#include <gtest/gtest.h>
#include <cstdint>
#include <memory>
#include <vector>

#include "Block.h"
#include "helpers.h"

namespace mespdec {

#ifndef ASSERT_CUDA_SUCCESS
#define ASSERT_CUDA_SUCCESS(err) ASSERT_FALSE(cuda::CudaError::IsFailure(err)) << (err).Text()
#endif

class BlockTest : public ::testing::Test {
protected:
    void SetUp() override { cudaGetLastError(); }
    void TearDown() override { cudaGetLastError(); }
};

TEST_F(BlockTest, CreateEmptyAndWithSize) {
    std::unique_ptr<cuda::Block<float>> empty_block;
    ASSERT_CUDA_SUCCESS(cuda::Block<float>::Create(empty_block, 0));
    ASSERT_NE(empty_block, nullptr);
    EXPECT_TRUE(empty_block->empty());
    EXPECT_EQ(empty_block->data(), nullptr);

    std::unique_ptr<cuda::Block<int32_t>> sized_block;
    ASSERT_CUDA_SUCCESS(cuda::Block<int32_t>::Create(sized_block, 128, 42));
    EXPECT_EQ(sized_block->size(), 128u);

    std::vector<int32_t> host_out;
    ASSERT_CUDA_SUCCESS(sized_block->to_vector(host_out));
    ASSERT_EQ(host_out.size(), 128u);
    for (int32_t v : host_out) {
        EXPECT_EQ(v, 42);
    }
}

TEST_F(BlockTest, U16AndI64InstantiationsForKvCacheAndKnobs) {
    // Validates the uint16_t (Paged KV cache pool) and int64_t (perf knobs / pool pointers) instantiations
    cuda::Block<uint16_t, cuda::MemoryType::Device> kv_block;
    ASSERT_CUDA_SUCCESS(kv_block.resize_fill(1024, static_cast<uint16_t>(0x3C00))); // FP16 1.0
    std::vector<uint16_t> host_kv;
    ASSERT_CUDA_SUCCESS(kv_block.to_vector(host_kv));
    ASSERT_EQ(host_kv.size(), 1024u);
    EXPECT_EQ(host_kv[0], 0x3C00);
    EXPECT_EQ(host_kv[1023], 0x3C00);

    cuda::Block<int64_t, cuda::MemoryType::Pinned> knobs_block;
    ASSERT_CUDA_SUCCESS(knobs_block.resize_fill(16, -1));
    // Test mutable operator[] added in MultiEngineSpeculativeDecoding
    knobs_block[1] = 1;
    EXPECT_EQ(knobs_block[0], -1);
    EXPECT_EQ(knobs_block[1], 1);
}

TEST_F(BlockTest, ZeroCopyMutableAccess) {
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_block;
    ASSERT_CUDA_SUCCESS(z_block.resize_fill(8, 0));
    z_block[0] = 151644;
    z_block[7] = 151645;

    std::vector<int32_t> out;
    ASSERT_CUDA_SUCCESS(z_block.to_vector(out));
    EXPECT_EQ(out[0], 151644);
    EXPECT_EQ(out[7], 151645);
}

TEST_F(BlockTest, MoveSemanticsAndSwap) {
    std::vector<int32_t> data = {10, 20, 30, 40};
    std::unique_ptr<cuda::Block<int32_t>> original;
    ASSERT_CUDA_SUCCESS(cuda::Block<int32_t>::Create(original, data));

    cuda::Block<int32_t> moved(std::move(*original));
    EXPECT_EQ(original->size(), 0u);
    EXPECT_EQ(original->data(), nullptr);
    EXPECT_EQ(moved.size(), 4u);

    std::vector<int32_t> check;
    ASSERT_CUDA_SUCCESS(moved.to_vector(check));
    EXPECT_EQ(check, data);
}

TEST_F(BlockTest, AsyncStreamResizePreservesData) {
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    std::vector<int32_t> init_data = {1, 2, 3};
    std::unique_ptr<cuda::Block<int32_t>> block;
    ASSERT_CUDA_SUCCESS(cuda::Block<int32_t>::Create(block, init_data, *stream));

    ASSERT_CUDA_SUCCESS(block->resize_fill(6, 99, *stream));

    std::vector<int32_t> out;
    ASSERT_CUDA_SUCCESS(block->to_vector(out, *stream));
    std::vector<int32_t> expected = {1, 2, 3, 99, 99, 99};
    EXPECT_EQ(out, expected);
}

TEST_F(BlockTest, TypedBlockLifecycleAndTransfer) {
    cuda::TypedBlock<float> tb;
    std::vector<float> in = {1.25f, 2.5f, 3.75f};
    ASSERT_CUDA_SUCCESS(tb.assign(in));
    EXPECT_EQ(tb.size(), 3u);
    EXPECT_EQ(tb.byte_size(), 3u * sizeof(float));

    std::vector<float> out;
    ASSERT_CUDA_SUCCESS(tb.to_vector(out));
    EXPECT_EQ(in, out);

    ASSERT_CUDA_SUCCESS(tb.fill_zero());
    ASSERT_CUDA_SUCCESS(tb.to_vector(out));
    for (float v : out) {
        EXPECT_FLOAT_EQ(v, 0.0f);
    }
}

} // namespace mespdec
