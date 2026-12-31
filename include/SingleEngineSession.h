#pragma once

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <NvInfer.h>
#include <NvInferPlugin.h>
#pragma GCC diagnostic pop

#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "Block.h"
#include "VerificationKernels.h"
#include "helpers.h"
#include "TwoStageSamplingScratch.h"

namespace mespdec {

// Model hyperparameters parsed from the engine's config.json
struct EngineModelConfig {
    int32_t num_layers = 24;
    int32_t num_kv_heads = 2;
    int32_t head_size = 64;
    int32_t tokens_per_block = 32;
    int32_t max_seq_len = 4096;
    int32_t max_draft_len = 0;
    int32_t vocab_size = 151665;
    int32_t vocab_size_padded = 151936;
    bool use_paged_context_fmha = false;
};

// Custom TensorRT Logger
class TrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TRT] " << msg << "\n";
        }
    }
};

// Manages a single TensorRT-LLM Engine (either Draft or Target), its Paged KV Cache,
// and dynamically introspected input + output tensor bindings.
class SingleEngineSession {
public:
    SingleEngineSession() = default;
    ~SingleEngineSession() = default;

    SingleEngineSession(const SingleEngineSession&) = delete;
    SingleEngineSession& operator=(const SingleEngineSession&) = delete;
    SingleEngineSession(SingleEngineSession&&) = delete;
    SingleEngineSession& operator=(SingleEngineSession&&) = delete;

    // Static config parser exposed for direct unit testing across TRT-LLM 0.12 / 1.2 JSON formats
    static EngineModelConfig ParseConfigJson(const std::filesystem::path& config_path);

    // Deserializes rank0.engine and parses config.json from the same directory
    cuda::CudaError Initialize(nvinfer1::IRuntime* runtime,
                               const std::filesystem::path& engine_path,
                               cudaStream_t stream,
                               int32_t max_kv_blocks = 71);

    // Returns required scratchpad size for IExecutionContext
    size_t GetContextMemorySize() const noexcept {
        return engine_ ? engine_->getDeviceMemorySizeV2() : 0;
    }

    // Binds shared device scratchpad memory to this engine's execution context
    cuda::CudaError BindSharedWorkspace(void* workspace_ptr);

    // Resets sequence state (KV cache cursor) before a new prompt
    cuda::CudaError Reset();

    // Runs Prefill (is_context=true) or Decode/Verification (is_context=false) from host token IDs.
    cuda::CudaError Forward(const std::vector<int32_t>& tokens,
                            int32_t past_kv_len,
                            bool is_context,
                            int32_t num_logits_to_gather,
                            bool use_gpu_prep = false);

    // Enqueues a 1-token Generation step where the input token ID is read directly
    // from d_token_ptr on the GPU (zero host sync required between draft steps).
    cuda::CudaError ForwardFromDeviceToken(const int32_t* d_token_ptr,
                                           int32_t past_kv_len);

    // Enqueues a (cur_k + 1)-token Target verification step where [d_0 .. d_{cur_k-1}]
    // are read directly from d_draft_proposals on the GPU (zero host sync required).
    cuda::CudaError ForwardTargetVerificationFromDevice(int32_t bonus_token,
                                                        const int32_t* d_draft_proposals,
                                                        int32_t cur_k,
                                                        int32_t past_kv_len);

    // Enqueues GPU ArgMax writing the winning token ID directly into d_out_token on the stream
    // without calling cudaStreamSynchronize.
    cuda::CudaError EnqueueArgMaxToDevice(int32_t logit_row,
                                          int32_t* d_out_token);

    // Fused: Enqueues GPU ArgMax for step d AND populates device input tensors for step d + 1,
    // plus enqueues step d + 1 when ForwardPreparedDraftStep is called next.
    cuda::CudaError EnqueueArgMaxAndPrepareNextDraft(int32_t logit_row,
                                                     int32_t* d_out_token,
                                                     int32_t next_past_kv_len);

    // Enqueues a 1-token Draft forward pass whose device tensors were already populated
    // by EnqueueArgMaxAndPrepareNextDraft.
    cuda::CudaError ForwardPreparedDraftStep(int32_t past_kv_len);

    cuda::CudaError EnqueueSampleAndPrepareNextDraft(int32_t logit_row,
                                                     const SamplingParams& params,
                                                     uint64_t step_counter,
                                                     int32_t row_idx,
                                                     int32_t* out_token_ptr,
                                                     float* d_draft_probs_ptr,
                                                     int32_t next_past_kv_len,
                                                     int32_t next_ctx_len,
                                                     TwoStageSamplingScratch* scratch = nullptr,
                                                     bool prepare_next_step = true);

    // Enqueues GPU stochastic sampling writing the selected token ID directly into d_out_token
    // without calling cudaStreamSynchronize.
    cuda::CudaError EnqueueSampleToDevice(int32_t logit_row,
                                          int32_t* d_out_token,
                                          const SamplingParams& sampling,
                                          uint64_t step_counter = 0,
                                          float* out_probs = nullptr);

    // Unified dispatcher: uses ArgMaxToken when sampling.IsGreedy(), else SampleToken.
    cuda::CudaError GetToken(int32_t logit_row,
                             int32_t& out_token,
                             bool use_gpu = false,
                             const SamplingParams& sampling = {},
                             uint64_t step_counter = 0);

    const float* GetDeviceLogitsPtr() const noexcept { return d_logits_.data(); }
    const EngineModelConfig& GetConfig() const noexcept { return cfg_; }
    const std::string& GetModelName() const noexcept { return model_name_; }
    int32_t GetPromptLen() const noexcept { return prompt_len_; }
    void SetPromptLen(int32_t len) noexcept { prompt_len_ = len; }

    // Introspection getters for dynamic tensor binding unit tests
    int32_t GetMaxProfile0Tokens() const noexcept { return max_profile0_tokens_; }
    bool HasPositionIds() const noexcept { return has_position_ids_; }
    size_t GetBoundInputCount() const noexcept { return bound_input_count_; }
    const std::vector<std::string>& GetUnboundInputNames() const noexcept {
        return unbound_input_names_;
    }
    float *GetSampleProbsScratch() {
        return d_sample_probs_scratch_.data();
    }
    TwoStageSamplingScratch *GetSamplingScratch() {
        return &sampling_scratch_;
    }
private:
    // CPU counterpart to EnqueueSampleToDevice: copies logit_row to host scratch,
    // applies temperature / top_k / top_p / Philox4x32 CDF, and writes out_token.
    cuda::CudaError SampleTokenCpu(int32_t logit_row,
                                   int32_t& out_token,
                                   const SamplingParams& sampling,
                                   uint64_t step_counter);

    // Explicit stochastic token selection (CPU D2H + softmax/discrete_distribution,
    // or GPU Philox4x32 softmax/CDF + sync). Does not delegate to ArgMaxToken.
    cuda::CudaError SampleToken(int32_t logit_row,
                                int32_t& out_token,
                                bool use_gpu,
                                const SamplingParams& sampling,
                                uint64_t step_counter = 0);

    cuda::CudaError BindShapesAndEnqueue(int32_t num_tokens,
                                         int32_t num_logits_to_gather);

    EngineModelConfig cfg_;
    std::string model_name_ = "unknown-model";
    cudaStream_t stream_ = nullptr;
    int32_t max_kv_blocks_ = 71;
    int32_t max_blocks_per_seq_ = 129;
    int32_t max_profile0_tokens_ = 64;
    int32_t prompt_len_ = 0;
    int32_t last_num_tokens_ = -1;
    int32_t last_num_logits_ = -1;
    bool has_position_ids_ = false;
    size_t bound_input_count_ = 0;                 // Count of dynamically bound input tensors
    std::vector<std::string> unbound_input_names_; // Tracks any unexpected engine inputs

    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    std::vector<float>  h_logits_scratch_;

    // Pre-allocated 2-stage multi-block sampling scratch (initialized once).
    TwoStageSamplingScratch sampling_scratch_;

    // --- Contiguous Paged KV Cache Pool in VRAM (FP16 stored as uint16_t) ---
    cuda::Block<uint16_t> d_kv_cache_pool_;

    // --- 7 GPU Device Input Tensors ---
    cuda::Block<int32_t> d_input_ids_;
    cuda::Block<int32_t> d_position_ids_;
    cuda::Block<int32_t> d_last_token_ids_;
    cuda::Block<int32_t> d_kv_cache_block_offsets_;
    cuda::Block<int32_t> d_sequence_length_;
    cuda::Block<int32_t> d_context_lengths_;
    cuda::Block<int32_t> d_cache_indirection_;

    // --- Up to 10 Host Staging Input Tensors ---
    cuda::HostStagingBlock<int32_t> h_kv_cache_block_offsets_;
    cuda::HostStagingBlock<int64_t> h_kv_cache_pool_pointers_;
    cuda::HostStagingBlock<int32_t> h_kv_cache_pool_mapping_;
    cuda::HostStagingBlock<int32_t> h_request_types_;
    cuda::HostStagingBlock<int32_t> h_past_kv_lengths_;
    cuda::HostStagingBlock<int32_t> h_context_lengths_;
    cuda::HostStagingBlock<int32_t> h_max_attn_window_sizes_;
    cuda::HostStagingBlock<int32_t> h_sink_token_length_;
    cuda::HostStagingBlock<int64_t> h_runtime_perf_knobs_;
    cuda::HostStagingBlock<int64_t> h_context_progress_;

    // --- 1 GPU Device Output Tensor (FP32 Logits) ---
    cuda::Block<float> d_logits_;
    // Scratch buffer so GPU stochastic sampling never passes out_probs == nullptr for large vocabs.
    cuda::Block<float> d_sample_probs_scratch_;
    // ZeroCopy mapped 1-element buffer for synchronous single-row GPU ArgMax output
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_argmax_token_;
};

} // namespace mespdec
