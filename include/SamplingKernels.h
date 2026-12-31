#pragma once

#include <cstdint>
#include "helpers.h"
#include "SamplingParams.h"
#include "TwoStageSamplingScratch.h"
#include "Block.h"

namespace mespdec {

// Shared multi-row ArgMax launcher reused by ArgMaxSingleRow and VerifySpeculativeStep.
cuda::CudaError ArgMaxRows(const float* d_logits,
                           int32_t vocab_size,
                           int32_t vocab_size_padded,
                           uint32_t num_rows,
                           int32_t* out_token_ptr,
                           cudaStream_t stream);

// Performs parallel warp/block ArgMax over a single logit row [0 .. vocab_size - 1]
// (masking padded columns >= vocab_size) and writes the winning token ID to out_token_ptr.
cuda::CudaError ArgMaxSingleRow(const float* d_logits_row,
                                int32_t vocab_size,
                                int32_t* out_token_ptr,
                                cudaStream_t stream);

// Stochastic sampler: applies temperature scaling + softmax over active vocab
// [0 .. vocab_size - 1] (ignoring padded columns) and samples 1 token using stateless
// Philox4x32-10 + warp-scan CDF. If out_probs is non-null, writes normalized probabilities.
cuda::CudaError SampleTokenFromLogits(const float* d_logits_row,
                                      int32_t vocab_size,
                                      float temperature,
                                      uint64_t seed,
                                      uint64_t step_counter,
                                      int32_t row_idx,
                                      int32_t* out_token_ptr,
                                      float* out_probs,
                                      cudaStream_t stream);

// Stochastic sampler: applies temperature scaling, optional top_k and sort-free
// top_p (nucleus) filtering, renormalization over active vocab [0 .. vocab_size - 1],
// and Philox4x32-10 inverse-CDF sampling. If out_probs is non-null, writes filtered probs.
cuda::CudaError SampleTokenWithParams(const float* d_logits_row,
                                      int32_t vocab_size,
                                      const SamplingParams& params,
                                      uint64_t step_counter,
                                      int32_t row_idx,
                                      int32_t* out_token_ptr,
                                      float* out_probs,
                                      cudaStream_t stream,
                                      TwoStageSamplingScratch* scratch = nullptr);

cuda::CudaError SampleTokenWithParamsTwoStage(const float* d_logits_row,
                                              int32_t vocab_size,
                                              const SamplingParams& params,
                                              uint64_t step_counter,
                                              int32_t row_idx,
                                              int32_t* out_token_ptr,
                                              float* out_probs,
                                              cudaStream_t stream,
                                              TwoStageSamplingScratch* scratch);

// Fused Draft sampler + next-step input prep:
// 1) Computes filtered probabilities q(x) via SamplingParams into out_probs (if non-null)
// 2) Samples token d_step via Philox4x32-10 into out_token_ptr
// 3) Populates the 5 device input tensors for Draft step d + 1 (zero host sync)
cuda::CudaError SampleAndPrepareDraft(const float* d_logits_row,
                                      int32_t vocab_size,
                                      const SamplingParams& params,
                                      uint64_t step_counter,
                                      int32_t row_idx,
                                      int32_t* out_token_ptr,
                                      float* out_probs,
                                      int32_t next_past_kv_len,
                                      int32_t next_total_seq_len,
                                      int32_t next_ctx_len,
                                      int32_t* d_next_input_ids,
                                      int32_t* d_next_position_ids,
                                      int32_t* d_next_last_token_ids,
                                      int32_t* d_next_sequence_length,
                                      int32_t* d_next_context_lengths,
                                      cudaStream_t stream,
                                      TwoStageSamplingScratch* scratch = nullptr,
                                      bool prepare_next_step = true);

cuda::CudaError SampleAndPrepareDraftTwoStage(const float* d_logits_row,
                                              int32_t vocab_size,
                                              const SamplingParams& params,
                                              uint64_t step_counter,
                                              int32_t row_idx,
                                              int32_t* out_token_ptr,
                                              float* out_probs,
                                              int32_t next_past_kv_len,
                                              int32_t next_total_seq_len,
                                              int32_t next_ctx_len,
                                              int32_t* d_next_input_ids,
                                              int32_t* d_next_position_ids,
                                              int32_t* d_next_last_token_ids,
                                              int32_t* d_next_sequence_length,
                                              int32_t* d_next_context_lengths,
                                              cudaStream_t stream,
                                              TwoStageSamplingScratch* scratch);

// Fused kernel: performs ArgMaxSingleRow for Draft step d AND simultaneously populates
// the 5 device input tensors for Draft step d + 1 in a single kernel launch.
cuda::CudaError ArgMaxAndPrepareDraft(const float* d_logits_row,
                                      int32_t vocab_size,
                                      int32_t* out_token_ptr,
                                      int32_t next_past_kv_len,
                                      int32_t next_total_seq_len,
                                      int32_t next_ctx_len,
                                      int32_t* d_next_input_ids,
                                      int32_t* d_next_position_ids,
                                      int32_t* d_next_last_token_ids,
                                      int32_t* d_next_sequence_length,
                                      int32_t* d_next_context_lengths,
                                      cudaStream_t stream);

cuda::CudaError SampleTwoStageMultiBlock(const float* d_logits_row,
                                         int32_t vocab_size,
                                         const SamplingParams& params,
                                         uint64_t step_counter,
                                         int32_t row_idx,
                                         int32_t* out_token_ptr,
                                         float* out_probs,
                                         cudaStream_t stream,
                                         TwoStageSamplingScratch* scratch,
                                         bool prepare_next_step,
                                         int32_t next_past_kv_len = 0,
                                         int32_t next_total_seq_len = 0,
                                         int32_t next_ctx_len = 0,
                                         int32_t* d_next_input_ids = nullptr,
                                         int32_t* d_next_position_ids = nullptr,
                                         int32_t* d_next_last_token_ids = nullptr,
                                         int32_t* d_next_sequence_length = nullptr,
                                         int32_t* d_next_context_lengths = nullptr);

} // namespace mespdec
