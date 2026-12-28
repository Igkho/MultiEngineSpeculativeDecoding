#include "TensorPrepKernels.h"

#include <cfloat>

using namespace cuda;

namespace mespdec {

namespace {

constexpr int32_t kWarpSize = 32;

// Single-CTA kernel that populates all 5 device input tensors from constant memory
__global__ void PrepareForwardTensorsKernel(ForwardInputPack pack,
                                            int32_t* __restrict__ d_input_ids,
                                            int32_t* __restrict__ d_position_ids,
                                            int32_t* __restrict__ d_last_token_ids,
                                            int32_t* __restrict__ d_sequence_length,
                                            int32_t* __restrict__ d_context_lengths) {
    int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (tid < pack.num_tokens) {
        d_input_ids[tid] = pack.tokens[tid];
        d_position_ids[tid] = pack.past_kv_len + tid;
    }

    if (tid < pack.num_logits_to_gather) {
        if (pack.num_logits_to_gather == 1) {
            d_last_token_ids[0] = pack.num_tokens;
        } else {
            int32_t start_idx = pack.num_tokens - pack.num_logits_to_gather;
            d_last_token_ids[tid] = start_idx + tid + 1;
        }
    }

    if (tid == 0) {
        d_sequence_length[0] = pack.total_seq_len;
        d_context_lengths[0] = pack.ctx_len;
    }
}

// Device-to-device preparation kernel for 1-token Draft steps (d = 1 .. K-1)
// and Target Verification step (reads draft proposals directly from GPU/ZeroCopy memory).
__global__ void PrepareDraftForwardFromDeviceKernel(const int32_t* __restrict__ d_token_ptr,
                                                    int32_t past_kv_len,
                                                    int32_t total_seq_len,
                                                    int32_t ctx_len,
                                                    int32_t* __restrict__ d_input_ids,
                                                    int32_t* __restrict__ d_position_ids,
                                                    int32_t* __restrict__ d_last_token_ids,
                                                    int32_t* __restrict__ d_sequence_length,
                                                    int32_t* __restrict__ d_context_lengths) {
    if (threadIdx.x == 0) {
        d_input_ids[0] = *d_token_ptr;
        d_position_ids[0] = past_kv_len;
        d_last_token_ids[0] = 1;
        d_sequence_length[0] = total_seq_len;
        d_context_lengths[0] = ctx_len;
    }
}

__global__ void PrepareTargetVerificationFromDeviceKernel(int32_t bonus_token,
                                                          const int32_t* __restrict__ d_draft_proposals,
                                                          int32_t cur_k,
                                                          int32_t past_kv_len,
                                                          int32_t total_seq_len,
                                                          int32_t ctx_len,
                                                          int32_t* __restrict__ d_input_ids,
                                                          int32_t* __restrict__ d_position_ids,
                                                          int32_t* __restrict__ d_last_token_ids,
                                                          int32_t* __restrict__ d_sequence_length,
                                                          int32_t* __restrict__ d_context_lengths) {
    int32_t tid = static_cast<int32_t>(threadIdx.x);
    int32_t num_tokens = cur_k + 1;

    if (tid < num_tokens) {
        d_input_ids[tid] = (tid == 0) ? bonus_token : d_draft_proposals[tid - 1];
        d_position_ids[tid] = past_kv_len + tid;
        d_last_token_ids[tid] = tid + 1;
    }

    if (tid == 0) {
        d_sequence_length[0] = total_seq_len;
        d_context_lengths[0] = ctx_len;
    }
}

// Pure-GPU initializer for d_kv_cache_block_offsets (avoids host-to-device copy from HostStagingBlock)
__global__ void InitKvCacheBlockOffsetsKernel(int32_t* __restrict__ d_offsets,
                                              int32_t active_blocks,
                                              int32_t max_blocks_per_seq,
                                              int32_t num_layers) {
    int32_t b = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b < active_blocks) {
        d_offsets[b] = 2 * b * num_layers;
        d_offsets[max_blocks_per_seq + b] = 2 * b * num_layers + 1;
    }
}

} // namespace

CudaError PrepareForwardTensors(const ForwardInputPack& pack,
                                int32_t* d_input_ids,
                                int32_t* d_position_ids,
                                int32_t* d_last_token_ids,
                                int32_t* d_sequence_length,
                                int32_t* d_context_lengths,
                                cudaStream_t stream) {
    PrepareForwardTensorsKernel<<<1, kWarpSize, 0, stream>>>(
        pack, d_input_ids, d_position_ids, d_last_token_ids,
        d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

// Host launchers for device-to-device Draft and Target input tensor preparation
CudaError PrepareDraftForwardFromDevice(const int32_t* d_token_ptr,
                                        int32_t past_kv_len,
                                        int32_t total_seq_len,
                                        int32_t ctx_len,
                                        int32_t* d_input_ids,
                                        int32_t* d_position_ids,
                                        int32_t* d_last_token_ids,
                                        int32_t* d_sequence_length,
                                        int32_t* d_context_lengths,
                                        cudaStream_t stream) {
    PrepareDraftForwardFromDeviceKernel<<<1, 1, 0, stream>>>(
        d_token_ptr, past_kv_len, total_seq_len, ctx_len,
        d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

CudaError PrepareTargetVerificationFromDevice(int32_t bonus_token,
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
                                              cudaStream_t stream) {
    PrepareTargetVerificationFromDeviceKernel<<<1, kWarpSize, 0, stream>>>(
        bonus_token, d_draft_proposals, cur_k, past_kv_len, total_seq_len, ctx_len,
        d_input_ids, d_position_ids, d_last_token_ids, d_sequence_length, d_context_lengths);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

// Host launcher for InitKvCacheBlockOffsetsKernel on the single source-of-truth stream
CudaError InitKvCacheBlockOffsets(int32_t* d_offsets,
                                  int32_t active_blocks,
                                  int32_t max_blocks_per_seq,
                                  int32_t num_layers,
                                  cudaStream_t stream) {
    if (d_offsets == nullptr || active_blocks < 0 || max_blocks_per_seq <= 0 ||
        active_blocks > max_blocks_per_seq || num_layers <= 0) {
        CUDA_GENERAL_ERROR("Invalid arguments in InitKvCacheBlockOffsets");
    }
    if (active_blocks == 0) {
        return CudaError();
    }
    KernelGrid grid(static_cast<unsigned int>(active_blocks), 128);
    InitKvCacheBlockOffsetsKernel<<<grid.gsize(), grid.bsize(), 0, stream>>>(
        d_offsets, active_blocks, max_blocks_per_seq, num_layers);
    CUDA_CHECK_KERNEL(stream);
    return CudaError();
}

} // namespace mespdec
