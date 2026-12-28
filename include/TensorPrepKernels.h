#pragma once

#include <cstdint>
#include "PhiloxRng.h"
#include "helpers.h"
#include "SamplingParams.h"
#include "SpeculativeVerifyKernels.h"

namespace mespdec {

// Small parameter pack passed by value to the GPU input-preparation kernel.
// Resides in the GPU constant parameter bank, eliminating 5 separate H2D memcpy + stream syncs.
struct ForwardInputPack {
    int32_t tokens[kMaxSpeculativeDraftLen + 1];
    int32_t num_tokens = 0;
    int32_t past_kv_len = 0;
    int32_t num_logits_to_gather = 1;
    int32_t total_seq_len = 0;
    int32_t ctx_len = 0;
};

// Populates d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length,
// and d_context_lengths in a single GPU kernel launch with zero H2D memcpy syncs.
cuda::CudaError PrepareForwardTensors(const ForwardInputPack& pack,
                                      int32_t* d_input_ids,
                                      int32_t* d_position_ids,
                                      int32_t* d_last_token_ids,
                                      int32_t* d_sequence_length,
                                      int32_t* d_context_lengths,
                                      cudaStream_t stream);

// Populates 1-token Draft input tensors directly from a device token pointer
// produced by the previous step's ArgMaxSingleRow (enables zero-sync Draft chaining).
cuda::CudaError PrepareDraftForwardFromDevice(const int32_t* d_token_ptr,
                                              int32_t past_kv_len,
                                              int32_t total_seq_len,
                                              int32_t ctx_len,
                                              int32_t* d_input_ids,
                                              int32_t* d_position_ids,
                                              int32_t* d_last_token_ids,
                                              int32_t* d_sequence_length,
                                              int32_t* d_context_lengths,
                                              cudaStream_t stream);

// Populates (cur_k + 1)-token Target verification input tensors directly from
// bonus_token and device/ZeroCopy d_draft_proposals[0 .. cur_k - 1] (zero host sync).
cuda::CudaError PrepareTargetVerificationFromDevice(int32_t bonus_token,
                                                    const int32_t* d_draft_proposals,
                                                    int32_t cur_k,
                                                    int32_t past_kv_len,
                                                    int32_t total_seq_len,
                                                    int32_t ctx_len,
                                                    int32_t* d_input_ids,
                                                    int32_t* d_position_ids,
                                                    int32_t* d_last_token_ids,
                                                    int32_t* d_sequence_length,
                                                    int32_t* d_context_lengths,
                                                    cudaStream_t stream);

// Initializes device Paged KV Cache block offsets directly on the GPU (no H2D cudaMemcpy)
cuda::CudaError InitKvCacheBlockOffsets(int32_t* d_offsets,
                                        int32_t active_blocks,
                                        int32_t max_blocks_per_seq,
                                        int32_t num_layers,
                                        cudaStream_t stream);

} // namespace mespdec
