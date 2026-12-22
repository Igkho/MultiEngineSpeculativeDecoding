#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "Block.h"
#include "NGramPreDrafter.h"
#include "PerformanceTimer.h"
#include "SingleEngineSession.h"
#include "VerificationKernels.h"
#include "helpers.h"

namespace mespdec {

// Top-level Multi-Engine Coordinator supporting:
// 1) Draft-Only, 2) Target-Only, and 3) Draft+Target Speculative Decoding
class SpeculativeEngine {
public:
    SpeculativeEngine() = default;
    SpeculativeEngine(const SpeculativeEngine&) = delete;
    SpeculativeEngine& operator=(const SpeculativeEngine&) = delete;
    ~SpeculativeEngine();

    // Loads TensorRT-LLM plugins, deserializes requested engine(s), and allocates
    // a single shared execution context scratchpad in VRAM.
    cuda::CudaError Initialize(const std::string& target_engine_path,
                               const std::string& draft_engine_path,
                               const std::string& plugin_so_path =
                                   "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so");

    // Mode 1: Run only the Draft engine (0.5B FP16)
    cuda::CudaError RunDraftOnly(const std::vector<int32_t>& prompt_tokens,
                                 int32_t max_new_tokens,
                                 GenerationResult& result,
                                 bool stop_on_eos = false,
                                 bool use_gpu_verify = false,
                                 const SamplingParams& sampling = {});

    // Mode 2: Run only the Main/Target engine (3B INT8-WO)
    cuda::CudaError RunTargetOnly(const std::vector<int32_t>& prompt_tokens,
                                  int32_t max_new_tokens,
                                  GenerationResult& result,
                                  bool stop_on_eos = false,
                                  bool use_gpu_verify = false,
                                  const SamplingParams& sampling = {});

    // Mode 3: Run Main/Target engine with Speculative Decoding using Draft engine + optional CPU N-Gram Pre-Drafter
    cuda::CudaError RunSpeculative(const std::vector<int32_t>& prompt_tokens,
                                   int32_t max_new_tokens,
                                   int32_t draft_k,
                                   GenerationResult& result,
                                   bool stop_on_eos = false,
                                   bool use_gpu_verify = false,
                                   const NGramConfig& ngram_cfg = NGramConfig{},
                                   const SamplingParams& sampling = {});

    // Single source of truth accessor for the runtime CUDA stream
    cudaStream_t GetStream() const noexcept {
        return stream_ ? static_cast<cudaStream_t>(*stream_) : nullptr;
    }

private:
    cuda::CudaError LoadTrtLlmPluginLibrary(const std::string& plugin_so_path);
    cuda::CudaError RunAutoregressive(SingleEngineSession& session,
                                      const std::string& label,
                                      const std::vector<int32_t>& prompt_tokens,
                                      int32_t max_new_tokens,
                                      GenerationResult& result,
                                      bool stop_on_eos = false,
                                      bool use_gpu_verify = false,
                                      const SamplingParams& sampling = {});

    TrtLogger logger_;
    void* plugin_lib_handle_ = nullptr;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<cuda::CudaStream> stream_;

    uint64_t rng_step_counter_ = 0;

    // Shared execution context scratchpad used by both Draft and Target engines
    cuda::Block<uint8_t, cuda::MemoryType::Device> d_shared_workspace_;

    // Scratch & ZeroCopy buffers for single-sync GPU pipeline
    cuda::Block<int32_t, cuda::MemoryType::Device> d_target_choices_scratch_;
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_draft_proposals_;
    cuda::TypedBlock<SpeculativeVerifyResult, cuda::MemoryType::ZeroCopy> z_verify_result_raw_;

    // Pre-allocated asynchronous GPU event timers for single-sync telemetry
    GpuTimer draft_fwd_timer_;
    GpuTimer target_fwd_timer_;
    GpuTimer verify_timer_;

    std::unique_ptr<SingleEngineSession> draft_session_;
    std::unique_ptr<SingleEngineSession> target_session_;
};

} // namespace mespdec
