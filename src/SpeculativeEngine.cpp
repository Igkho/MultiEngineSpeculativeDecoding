#include "SpeculativeEngine.h"
#include "CpuSampling.h"

#include <algorithm>
#include <dlfcn.h>
#include <iostream>
#include <cmath>
#include <numeric>

// Add NVTX scoped ranges to attribute TRT-LLM unnamed kernels to pipeline stages.
#include <nvtx3/nvToolsExt.h>

namespace {
// RAII helper for NVTX push/pop ranges.
struct NvtxScopedRange {
    explicit NvtxScopedRange(const char* name) noexcept { nvtxRangePushA(name); }
    ~NvtxScopedRange() noexcept { nvtxRangePop(); }
    NvtxScopedRange(const NvtxScopedRange&) = delete;
    NvtxScopedRange& operator=(const NvtxScopedRange&) = delete;
};
} // namespace

using namespace cuda;

namespace mespdec {

namespace {

// Helper to check for Qwen2.5 EOS tokens (<|endoftext|>=151643, <|im_end|>=151645)
inline bool IsEosToken(int32_t token_id) noexcept {
    return token_id == 151643 || token_id == 151645;
}

} // namespace



// ============================================================================
// SpeculativeEngine Implementation
// ============================================================================

SpeculativeEngine::~SpeculativeEngine() {
    draft_session_.reset();
    target_session_.reset();
    runtime_.reset();
    stream_.reset();
    if (plugin_lib_handle_) {
        dlclose(plugin_lib_handle_);
        plugin_lib_handle_ = nullptr;
    }
}

CudaError SpeculativeEngine::LoadTrtLlmPluginLibrary(const std::string& plugin_so_path) {
    initLibNvInferPlugins(&logger_, "");

    std::string resolved_path = plugin_so_path;
    if (!std::filesystem::exists(resolved_path)) {
        const std::vector<std::string> fallbacks = {
            "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so",
            "/usr/local/lib/python3.10/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so",
            "/opt/tensorrt_llm/lib/libnvinfer_plugin_tensorrt_llm.so"
        };
        for (const auto& candidate : fallbacks) {
            if (std::filesystem::exists(candidate)) {
                resolved_path = candidate;
                break;
            }
        }
    }

    plugin_lib_handle_ = dlopen(resolved_path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    if (!plugin_lib_handle_) {
        CUDA_GENERAL_ERROR(std::string("dlopen failed for ") + resolved_path + ": " + dlerror());
    }

    using InitTrtLlmPluginsFn = bool (*)(void*, const char*);
    auto init_fn = reinterpret_cast<InitTrtLlmPluginsFn>(
        dlsym(plugin_lib_handle_, "initTrtLlmPlugins"));
    if (!init_fn) {
        CUDA_GENERAL_ERROR("Could not find symbol initTrtLlmPlugins in " + resolved_path);
    }

    if (!init_fn(&logger_, "tensorrt_llm")) {
        CUDA_GENERAL_ERROR("initTrtLlmPlugins returned false");
    }

    std::cout << "[Init] Registered TensorRT-LLM plugins under namespace 'tensorrt_llm'\n";
    return CudaError();
}

CudaError SpeculativeEngine::Initialize(const std::string& target_engine_path,
                                        const std::string& draft_engine_path,
                                        const std::string& plugin_so_path) {
    CUDA_TRY(CudaStream::Create(stream_, cudaStreamNonBlocking));
    CUDA_TRY(LoadTrtLlmPluginLibrary(plugin_so_path));

    runtime_.reset(nvinfer1::createInferRuntime(logger_));
    if (!runtime_) {
        CUDA_GENERAL_ERROR("Failed to create nvinfer1::IRuntime");
    }

    size_t max_workspace_bytes = 0;

    if (!draft_engine_path.empty()) {
        draft_session_ = std::make_unique<SingleEngineSession>();
        CUDA_TRY(draft_session_->Initialize(runtime_.get(), draft_engine_path, *stream_, 71));
        max_workspace_bytes = std::max(max_workspace_bytes, draft_session_->GetContextMemorySize());
    }

    if (!target_engine_path.empty()) {
        target_session_ = std::make_unique<SingleEngineSession>();
        CUDA_TRY(target_session_->Initialize(runtime_.get(), target_engine_path, *stream_, 71));
        max_workspace_bytes = std::max(max_workspace_bytes, target_session_->GetContextMemorySize());
    }

    // Allocate a single shared execution context scratchpad in VRAM for both engines
    if (max_workspace_bytes > 0) {
        CUDA_TRY(d_shared_workspace_.resize(max_workspace_bytes, *stream_));
        double ws_mb = static_cast<double>(max_workspace_bytes) / (1024.0 * 1024.0);
        std::cout << "[Init] Allocated shared IExecutionContext scratchpad: " << ws_mb << " MiB\n";

        if (draft_session_) {
            CUDA_TRY(draft_session_->BindSharedWorkspace(d_shared_workspace_.data()));
        }
        if (target_session_) {
            CUDA_TRY(target_session_->BindSharedWorkspace(d_shared_workspace_.data()));
        }
    }

    const int32_t draft_vocab = draft_session_ ? draft_session_->GetConfig().vocab_size : 0;
    const int32_t target_vocab = target_session_ ? target_session_->GetConfig().vocab_size : 0;
    prob_vocab_size_ = std::max(draft_vocab, target_vocab);
    if (prob_vocab_size_ > 0) {
        CUDA_TRY(d_draft_probs_.resize(
            static_cast<size_t>(kMaxSpeculativeDraftLen) * prob_vocab_size_, *stream_));
        CUDA_TRY(d_target_probs_.resize(
            static_cast<size_t>(kMaxSpeculativeDraftLen + 1) * prob_vocab_size_, *stream_));
        CUDA_TRY(d_accept_flags_.resize(kMaxSpeculativeDraftLen, *stream_));
    }

    CUDA_TRY(d_target_choices_scratch_.resize(kMaxSpeculativeDraftLen + 1, *stream_));
    // Allocate ZeroCopy draft proposals buffer and initialize async GPU event timers
    CUDA_TRY(z_draft_proposals_.resize(kMaxSpeculativeDraftLen, *stream_));
    CUDA_TRY(z_verify_result_raw_.resize(1, *stream_));
    CUDA_TRY(z_verify_result_raw_.fill_zero(*stream_));

    CUDA_TRY(draft_fwd_timer_.Initialize());
    CUDA_TRY(target_fwd_timer_.Initialize());
    CUDA_TRY(verify_timer_.Initialize());

    return CudaError();
}

CudaError SpeculativeEngine::RunAutoregressive(SingleEngineSession& session,
                                               const std::string& label,
                                               const std::vector<int32_t>& prompt_tokens,
                                               int32_t max_new_tokens,
                                               GenerationResult& result,
                                               bool stop_on_eos,
                                               bool use_gpu_verify,
                                               const SamplingParams& sampling) {
    rng_step_counter_ = 0;
    result = GenerationResult{};
    result.mode_label = label;
    result.used_gpu_verify = use_gpu_verify;
    result.prompt_tokens_count = static_cast<int32_t>(prompt_tokens.size());
    CUDA_TRY(session.Reset());
    session.SetPromptLen(static_cast<int32_t>(prompt_tokens.size()));

    Stopwatch wall_sw;
    Stopwatch stage_sw;
    wall_sw.Start();

    // Context Prefill Phase
    int32_t past_kv_len = 0;
    stage_sw.Start();
    CUDA_TRY(session.Forward(prompt_tokens, past_kv_len,
                             /*is_context=*/true, 1, use_gpu_verify));
    CUDA_TRY(cudaStreamSynchronize(*stream_));
    result.prefill_ms = stage_sw.StopMs();
    past_kv_len += static_cast<int32_t>(prompt_tokens.size());

    int32_t next_token = 0;
    stage_sw.Start();
    CUDA_TRY(session.GetToken(0, next_token, use_gpu_verify, sampling, rng_step_counter_++));
    result.sample_d2h_ms += stage_sw.StopMs();
    result.output_tokens.push_back(next_token);
    result.total_steps = 1;

    // 2. Autoregressive Decode Loop (1 token per step)
    for (int32_t step = 1; step < max_new_tokens; ++step) {
        if (stop_on_eos && IsEosToken(next_token)) {
            break;
        }
        if (use_gpu_verify) {
            // Single-sync autoregressive step using GpuTimer
            CUDA_TRY(target_fwd_timer_.Start(*stream_));
            CUDA_TRY(session.Forward({next_token}, past_kv_len, /*is_context=*/false, 1, true));
            CUDA_TRY(target_fwd_timer_.Stop(*stream_));

            CUDA_TRY(verify_timer_.Start(*stream_));
            CUDA_TRY(session.EnqueueSampleToDevice(0, z_draft_proposals_.data(),
                                                   sampling, rng_step_counter_++,
                                                   session.GetSampleProbsScratch()));
            CUDA_TRY(verify_timer_.Stop(*stream_));

            CUDA_TRY(cudaStreamSynchronize(*stream_));
            next_token = z_draft_proposals_[0];

            float fwd_ms = 0.0f;
            float samp_ms = 0.0f;
            CUDA_TRY(target_fwd_timer_.ElapsedMs(fwd_ms, false));
            CUDA_TRY(verify_timer_.ElapsedMs(samp_ms, false));

            if (&session == draft_session_.get()) {
                result.draft_forward_ms += fwd_ms;
            } else {
                result.target_forward_ms += fwd_ms;
            }
            result.sample_d2h_ms += samp_ms;
        } else {
            stage_sw.Start();
            CUDA_TRY(session.Forward({next_token}, past_kv_len, /*is_context=*/false, 1, false));
            CUDA_TRY(cudaStreamSynchronize(*stream_));
            double step_fwd_ms = stage_sw.StopMs();
            if (&session == draft_session_.get()) {
                result.draft_forward_ms += step_fwd_ms;
            } else {
                result.target_forward_ms += step_fwd_ms;
            }

            stage_sw.Start();
            CUDA_TRY(session.GetToken(0, next_token, /*use_gpu=*/false, sampling, rng_step_counter_++));
            result.sample_d2h_ms += stage_sw.StopMs();
        }

        past_kv_len += 1;
        result.output_tokens.push_back(next_token);
        result.total_steps++;
    }

    result.elapsed_seconds = wall_sw.StopSeconds();
    result.decode_ms = (result.elapsed_seconds * 1000.0) - result.prefill_ms;
    result.tokens_per_sec = static_cast<double>(result.output_tokens.size()) /
                            result.elapsed_seconds;
    result.decode_tokens_per_sec = (result.decode_ms > 0.0)
                                       ? (static_cast<double>(result.output_tokens.size() - 1) *
                                          1000.0 / result.decode_ms)
                                       : result.tokens_per_sec;
    result.ms_per_token = (result.elapsed_seconds * 1000.0) /
                          std::max<size_t>(1, result.output_tokens.size());
    result.ms_per_step = (result.elapsed_seconds * 1000.0) /
                         std::max(1, result.total_steps);
    result.tokens_per_step = 1.0;

    result.PrintReport(std::cout);
    return CudaError();
}

CudaError SpeculativeEngine::RunDraftOnly(const std::vector<int32_t>& prompt_tokens,
                                          int32_t max_new_tokens,
                                          GenerationResult& result,
                                          bool stop_on_eos,
                                          bool use_gpu_verify,
                                          const SamplingParams& sampling) {
    if (!draft_session_) {
        CUDA_GENERAL_ERROR("Draft session is not initialized");
    }
    const std::string label = "DRAFT-ONLY (" + draft_session_->GetModelName() + ")";
    return RunAutoregressive(*draft_session_, label,
                             prompt_tokens, max_new_tokens, result, stop_on_eos,
                             use_gpu_verify, sampling);
}

CudaError SpeculativeEngine::RunTargetOnly(const std::vector<int32_t>& prompt_tokens,
                                           int32_t max_new_tokens,
                                           GenerationResult& result,
                                           bool stop_on_eos,
                                           bool use_gpu_verify,
                                           const SamplingParams& sampling) {
    if (!target_session_) {
        CUDA_GENERAL_ERROR("Target session is not initialized");
    }
    const std::string label = "TARGET-ONLY (" + target_session_->GetModelName() + ")";
    return RunAutoregressive(*target_session_, label,
                             prompt_tokens, max_new_tokens, result, stop_on_eos,
                             use_gpu_verify, sampling);
}

bool SpeculativeEngine::CommitSpeculativeStep(int32_t n_accepted,
                                              int32_t cur_k,
                                              const int32_t* accepted_tokens,
                                              int32_t next_bonus_token,
                                              bool used_ngram_step,
                                              int32_t max_new_tokens,
                                              bool stop_on_eos,
                                              NGramPreDrafter& pre_drafter,
                                              int32_t& verified_kv_len,
                                              int32_t& out_bonus_token,
                                              GenerationResult& result) {
    bool hit_eos = false;
    int32_t actual_accepted = 0;

    for (int32_t d = 0; d < n_accepted; ++d) {
        const int32_t tok = accepted_tokens[d];
        result.output_tokens.push_back(tok);
        pre_drafter.AppendVerifiedToken(tok);
        actual_accepted++;
        result.accepted_tokens++;
        if (used_ngram_step) {
            result.ngram_accepted_tokens++;
        }
        if (stop_on_eos && IsEosToken(tok)) {
            hit_eos = true;
            break;
        }
        if (static_cast<int32_t>(result.output_tokens.size()) >= max_new_tokens) {
            break;
        }
    }

    if (actual_accepted < static_cast<int32_t>(result.acceptance_histogram.size())) {
        result.acceptance_histogram[actual_accepted]++;
    }
    if (hit_eos || static_cast<int32_t>(result.output_tokens.size()) >= max_new_tokens) {
        return false;
    }

    result.output_tokens.push_back(next_bonus_token);
    pre_drafter.AppendVerifiedToken(next_bonus_token);
    if (stop_on_eos && IsEosToken(next_bonus_token)) {
        return false;
    }

    verified_kv_len += (1 + actual_accepted);
    pre_drafter.ReconcileDraftKvCursor(verified_kv_len);
    out_bonus_token = next_bonus_token;
    return static_cast<int32_t>(result.output_tokens.size()) < max_new_tokens;
}

cuda::CudaError SpeculativeEngine::DraftProposalsCpu(int32_t cur_k,
                                                     int32_t verified_kv_len,
                                                     bool used_ngram_step,
                                                     const SamplingParams& sampling,
                                                     NGramPreDrafter& pre_drafter,
                                                     std::vector<int32_t>& catchup_tokens,
                                                     std::vector<int32_t>& out_proposals,
                                                     std::vector<std::vector<double>>& out_draft_probs,
                                                     Stopwatch& stage_sw,
                                                     GenerationResult& result) {
    out_proposals.assign(static_cast<size_t>(cur_k), 0);
    out_draft_probs.assign(static_cast<size_t>(cur_k), {});

    if (used_ngram_step) {
        result.ngram_steps++;
        result.ngram_drafted_tokens += cur_k;
        for (int32_t d = 0; d < cur_k; ++d) {
            out_proposals[static_cast<size_t>(d)] = z_draft_proposals_[d];
        }
        result.drafted_tokens += cur_k;
        return CudaError();
    }

    const int32_t draft_vocab = draft_session_->GetConfig().vocab_size;
    const int32_t draft_vocab_padded = draft_session_->GetConfig().vocab_size_padded;
    std::vector<float> h_draft_logits(static_cast<size_t>(draft_vocab_padded), 0.0f);

    for (int32_t d = 0; d < cur_k; ++d) {
        stage_sw.Start();
        if (d == 0) {
            const int32_t catchup_past_kv = pre_drafter.ConsumeDraftCatchupSlice(
                verified_kv_len, catchup_tokens);
            CUDA_TRY(draft_session_->Forward(catchup_tokens, catchup_past_kv,
                                             /*is_context=*/false, 1, false));
        } else {
            const int32_t step_past_kv = pre_drafter.GetDraftKvCursor();
            CUDA_TRY(draft_session_->Forward({out_proposals[static_cast<size_t>(d - 1)]},
                                             step_past_kv, /*is_context=*/false, 1, false));
            pre_drafter.AdvanceDraftKvCursor(1);
        }
        CUDA_TRY(cudaStreamSynchronize(*stream_));
        result.draft_forward_ms += stage_sw.StopMs();

        int32_t draft_out = 0;
        stage_sw.Start();
        if (sampling.IsGreedy()) {
            CUDA_TRY(draft_session_->GetToken(0, draft_out, false, SamplingParams::Greedy(), 0ULL));
        } else {
            CUDA_TRY(cudaMemcpyAsync(h_draft_logits.data(),
                                     draft_session_->GetDeviceLogitsPtr(),
                                     static_cast<size_t>(draft_vocab_padded) * sizeof(float),
                                     cudaMemcpyDeviceToHost, *stream_));
            CUDA_TRY(cudaStreamSynchronize(*stream_));
            const CpuFilteredDist dist = ComputeCpuFilteredProbs(
                h_draft_logits.data(), draft_vocab, sampling);
            out_draft_probs[static_cast<size_t>(d)] = dist.probs;
            draft_out = SampleFromProbsPhilox(dist.probs, sampling.seed,
                                              rng_step_counter_++, d, 0U, dist.argmax);
        }
        result.sample_d2h_ms += stage_sw.StopMs();
        out_proposals[static_cast<size_t>(d)] = draft_out;
    }

    result.drafted_tokens += cur_k;
    return CudaError();
}

cuda::CudaError SpeculativeEngine::VerifyProposalsCpu(int32_t cur_k,
                                                      int32_t verified_kv_len,
                                                      int32_t bonus_token,
                                                      bool used_ngram_step,
                                                      const SamplingParams& sampling,
                                                      const std::vector<int32_t>& draft_proposals,
                                                      const std::vector<std::vector<double>>& draft_probs,
                                                      std::vector<int32_t>& out_accepted_tokens,
                                                      int32_t& out_n_accepted,
                                                      int32_t& out_next_bonus_token,
                                                      Stopwatch& stage_sw,
                                                      GenerationResult& result) {
    out_accepted_tokens.assign(static_cast<size_t>(cur_k + 1), 0);
    out_n_accepted = 0;
    out_next_bonus_token = 0;

    std::vector<int32_t> target_inputs(static_cast<size_t>(cur_k + 1));
    target_inputs[0] = bonus_token;
    for (int32_t d = 0; d < cur_k; ++d) {
        target_inputs[static_cast<size_t>(d + 1)] = draft_proposals[static_cast<size_t>(d)];
    }

    stage_sw.Start();
    CUDA_TRY(target_session_->Forward(target_inputs, verified_kv_len,
                                      /*is_context=*/false, cur_k + 1, false));
    CUDA_TRY(cudaStreamSynchronize(*stream_));
    result.target_forward_ms += stage_sw.StopMs();

    if (sampling.IsGreedy()) {
        for (int32_t d = 0; d < cur_k; ++d) {
            int32_t target_choice = 0;
            stage_sw.Start();
            CUDA_TRY(target_session_->GetToken(d, target_choice, false, SamplingParams::Greedy(), 0ULL));
            result.sample_d2h_ms += stage_sw.StopMs();

            if (target_choice == draft_proposals[static_cast<size_t>(d)]) {
                out_accepted_tokens[static_cast<size_t>(out_n_accepted++)] = target_choice;
            } else {
                out_next_bonus_token = target_choice;
                break;
            }
        }
        if (out_n_accepted == cur_k) {
            stage_sw.Start();
            CUDA_TRY(target_session_->GetToken(cur_k, out_next_bonus_token, false,
                                               SamplingParams::Greedy(), 0ULL));
            result.sample_d2h_ms += stage_sw.StopMs();
        }
        return CudaError();
    }

    const auto& target_cfg = target_session_->GetConfig();
    const int32_t target_vocab = target_cfg.vocab_size;
    const int32_t target_vocab_padded = target_cfg.vocab_size_padded;
    const size_t target_rows = static_cast<size_t>(cur_k + 1);
    const uint64_t step_id = rng_step_counter_++;

    stage_sw.Start();
    std::vector<float> h_target_logits(target_rows * static_cast<size_t>(target_vocab_padded), 0.0f);
    CUDA_TRY(cudaMemcpyAsync(h_target_logits.data(),
                             target_session_->GetDeviceLogitsPtr(),
                             target_rows * static_cast<size_t>(target_vocab_padded) * sizeof(float),
                             cudaMemcpyDeviceToHost, *stream_));
    CUDA_TRY(cudaStreamSynchronize(*stream_));

    std::vector<CpuFilteredDist> target_dists(target_rows);
    for (int32_t r = 0; r <= cur_k; ++r) {
        const float* row_ptr = h_target_logits.data() +
                               static_cast<size_t>(r) * static_cast<size_t>(target_vocab_padded);
        target_dists[static_cast<size_t>(r)] = ComputeCpuFilteredProbs(
            row_ptr, target_vocab, sampling);
    }

    int32_t rejected_idx = cur_k;
    for (int32_t d = 0; d < cur_k; ++d) {
        const int32_t prop = draft_proposals[static_cast<size_t>(d)];
        const auto& p_probs = target_dists[static_cast<size_t>(d)].probs;
        const double p_val = (prop >= 0 && prop < target_vocab) ? p_probs[static_cast<size_t>(prop)] : 0.0;
        const double q_val = used_ngram_step
                                 ? 1.0
                                 : ((prop >= 0 && prop < target_vocab)
                                        ? draft_probs[static_cast<size_t>(d)][static_cast<size_t>(prop)]
                                        : 0.0);
        Philox4x32State rng = Philox4x32::MakeState(sampling.seed, step_id, d, 1U);
        const double u = static_cast<double>(Philox4x32::Uniform01(rng));
        if (u * q_val <= p_val) {
            out_accepted_tokens[static_cast<size_t>(out_n_accepted++)] = prop;
        } else {
            rejected_idx = d;
            break;
        }
    }

    const auto& bonus_dist = target_dists[static_cast<size_t>(rejected_idx)];
    if (rejected_idx == cur_k) {
        out_next_bonus_token = SampleFromProbsPhilox(
            bonus_dist.probs, sampling.seed, step_id, rejected_idx, 2U, bonus_dist.argmax);
    } else {
        const int32_t rejected_tok = draft_proposals[static_cast<size_t>(rejected_idx)];
        const std::vector<double>* q_ptr = used_ngram_step
                                               ? nullptr
                                               : &draft_probs[static_cast<size_t>(rejected_idx)];
        std::vector<double> residual;
        if (ComputeCpuResidualProbs(bonus_dist.probs, q_ptr, used_ngram_step, rejected_tok, residual)) {
            out_next_bonus_token = SampleFromProbsPhilox(
                residual, sampling.seed, step_id, rejected_idx, 2U, bonus_dist.argmax);
        } else {
            out_next_bonus_token = SampleFromProbsPhilox(
                bonus_dist.probs, sampling.seed, step_id, rejected_idx, 2U, bonus_dist.argmax);
        }
    }
    result.sample_d2h_ms += stage_sw.StopMs();
    return CudaError();
}

CudaError SpeculativeEngine::RunSpeculative(const std::vector<int32_t>& prompt_tokens,
                                            int32_t max_new_tokens,
                                            int32_t draft_k,
                                            GenerationResult& result,
                                            bool stop_on_eos,
                                            bool use_gpu_verify,
                                            const NGramConfig& ngram_cfg,
                                            const SamplingParams& sampling) {
    if (!draft_session_ || !target_session_) {
        CUDA_GENERAL_ERROR("Both Draft and Target sessions must be initialized for Speculative mode");
    }
    //Guard against draft_k exceeding the Target engine's compiled MaxDraftLen profile
    int32_t engine_max_draft = target_session_->GetConfig().max_draft_len;
    if (engine_max_draft <= 0) {
        CUDA_GENERAL_ERROR("Target engine has MaxDraftLen=0 (not compiled for speculative decoding). "
                           "Rebuild with --speculative_decoding_mode draft_tokens_external --max_draft_len K.");
    }
    if (draft_k > engine_max_draft) {
        std::cerr << "[WARN] Requested --draft-k=" << draft_k
                  << " exceeds Target engine's compiled MaxDraftLen=" << engine_max_draft
                  << ". Clamping draft_k to " << engine_max_draft
                  << " (rebuild Target engine with --max_draft_len " << draft_k
                  << " to test larger K).\n";
        draft_k = engine_max_draft;
    }
    rng_step_counter_ = 0;
    result = GenerationResult{};
    result.mode_label = "SPECULATIVE (" + draft_session_->GetModelName() +
                        " Draft + " + target_session_->GetModelName() + " Target" +
                        (ngram_cfg.enabled ? " + CPU N-Gram" : "") + ")";
    result.used_gpu_verify = use_gpu_verify;
    result.used_stochastic_cpu_fallback = (!use_gpu_verify && !sampling.IsGreedy());
    result.prompt_tokens_count = static_cast<int32_t>(prompt_tokens.size());
    result.draft_k = draft_k;
    result.acceptance_histogram.assign(draft_k + 1, 0);

    CUDA_TRY(draft_session_->Reset());
    CUDA_TRY(target_session_->Reset());

    const int32_t prompt_len = static_cast<int32_t>(prompt_tokens.size());
    draft_session_->SetPromptLen(prompt_len);
    target_session_->SetPromptLen(prompt_len);

    Stopwatch wall_sw;
    Stopwatch stage_sw;
    Stopwatch ngram_sw;
    wall_sw.Start();

    // 1. Prefill both Draft and Target engines with the prompt
    stage_sw.Start();
    {
        // Label prefill phase.
        NvtxScopedRange range("Speculative_Prefill");
        CUDA_TRY(draft_session_->Forward(prompt_tokens, 0,
                                         /*is_context=*/true, 1, use_gpu_verify));
        CUDA_TRY(target_session_->Forward(prompt_tokens, 0,
                                         /*is_context=*/true, 1, use_gpu_verify));
        CUDA_TRY(cudaStreamSynchronize(*stream_));
    }
    result.prefill_ms = stage_sw.StopMs();

    int32_t verified_kv_len = prompt_len;
    int32_t bonus_token = 0;
    stage_sw.Start();
    CUDA_TRY(target_session_->GetToken(0, bonus_token, use_gpu_verify,
                                       sampling, rng_step_counter_++));
    result.sample_d2h_ms += stage_sw.StopMs();
    result.output_tokens.push_back(bonus_token);

    // Initialize CPU N-Gram Pre-Drafter & Generalized M-Token Draft KV Catch-up Manager
    NGramPreDrafter pre_drafter(ngram_cfg);
    pre_drafter.Reset(prompt_tokens, /*initial_draft_kv_len=*/prompt_len);
    pre_drafter.AppendVerifiedToken(bonus_token);
    std::vector<int32_t> catchup_tokens;
    catchup_tokens.reserve(64);

    // 2. Speculative Decoding Loop: [Draft x K] -> [Target x 1 (K+1 tokens)] -> Verify & Rewind KV
    while (static_cast<int32_t>(result.output_tokens.size()) < max_new_tokens) {
        if (stop_on_eos && IsEosToken(bonus_token)) {
            break;
        }
        result.total_steps++;

        int32_t remaining = max_new_tokens - static_cast<int32_t>(result.output_tokens.size());
        int32_t max_step_k = std::min(draft_k, remaining);

        // Step A: Try Zero-Cost CPU N-Gram Lookup (~0.5 microseconds in L1 cache)
        ngram_sw.Start();
        int32_t ngram_k = pre_drafter.TryDraft(max_step_k, z_draft_proposals_.data());
        result.ngram_lookup_ms += ngram_sw.StopMs();

        const bool used_ngram_step = (ngram_k > 0);
        const int32_t cur_k = used_ngram_step ? ngram_k : max_step_k;

        int32_t n_accepted = 0;
        int32_t next_bonus_token = 0;
        bool hit_eos = false;

        // Branch between the Single-Sync GPU Pipeline (-g) and the Standard CPU Path
        if (use_gpu_verify) {

            if (!used_ngram_step) {
                // Label K-step Draft forward + sampling/prep.
                NvtxScopedRange range("Speculative_Draft_K");

                const int32_t draft_vocab = draft_session_->GetConfig().vocab_size;
                const bool has_draft_prob_buf =
                    (prob_vocab_size_ >= draft_vocab) &&
                    (d_draft_probs_.size() >= static_cast<size_t>(cur_k) * draft_vocab);

                // Record a single GPU timer pair around the entire K-step Draft sequence
                CUDA_TRY(draft_fwd_timer_.Start(*stream_));

                for (int32_t d = 0; d < cur_k; ++d) {
                    if (d == 0) {
                        // Generalized M-token fused Chunked Context catch-up (handles M=1, M=2, or M>2 after N-Gram steps!)
                        int32_t catchup_past_kv = pre_drafter.ConsumeDraftCatchupSlice(
                            verified_kv_len, catchup_tokens);
                        CUDA_TRY(draft_session_->Forward(
                            catchup_tokens, catchup_past_kv, /*is_context=*/false, 1, true));
                    } else {
                        // Device input tensors were already populated by d-1's EnqueueArgMaxAndPrepareNextDraft!
                        int32_t step_past_kv = pre_drafter.GetDraftKvCursor();
                        CUDA_TRY(draft_session_->ForwardPreparedDraftStep(step_past_kv));
                        pre_drafter.AdvanceDraftKvCursor(1);
                    }

                    const int32_t next_past_kv = pre_drafter.GetDraftKvCursor();
                    int32_t* out_tok_ptr = &z_draft_proposals_.data()[d];

                    if (sampling.IsGreedy()) {
                        if (d + 1 < cur_k) {
                            // Fused: ArgMax for step d + input tensor preparation for step d + 1 in 1 kernel launch
                            CUDA_TRY(draft_session_->EnqueueArgMaxAndPrepareNextDraft(
                                0, out_tok_ptr, pre_drafter.GetDraftKvCursor()));
                        } else {
                            CUDA_TRY(draft_session_->EnqueueArgMaxToDevice(0, out_tok_ptr));
                        }
                    } else {
                        if (!has_draft_prob_buf) {
                            CUDA_GENERAL_ERROR("d_draft_probs_ capacity insufficient for stochastic drafting");
                        }
                        // Only prepare next-step tensors when another draft step follows.
                        const int32_t prep_past_kv = (d + 1 < cur_k) ? next_past_kv : -1;
                        if (d + 1 < cur_k) {
                            CUDA_TRY(draft_session_->EnqueueSampleAndPrepareNextDraft(0,
                                                                                      sampling,
                                                                                      rng_step_counter_++,
                                                                                      d,
                                                                                      out_tok_ptr,
                                                                                      d_draft_probs_.data(),
                                                                                      prep_past_kv,
                                                                                      prompt_len,
                                                                                      draft_session_->GetSamplingScratch()));
                        } else {
                            CUDA_TRY(draft_session_->EnqueueSampleToDevice(0,
                                                                           out_tok_ptr,
                                                                           sampling,
                                                                           rng_step_counter_++,
                                                                           d_draft_probs_.data() +
                                                                            static_cast<size_t>(d) * draft_vocab));
                        }
                    }
                }
                CUDA_TRY(draft_fwd_timer_.Stop(*stream_));
            } else {
                result.ngram_steps++;
                result.ngram_drafted_tokens += cur_k;
            }

            result.drafted_tokens += cur_k;

            // Enqueue Target verification reading z_draft_proposals_[0..cur_k-1] on the GPU
            {
                // Label Target (K+1) verification forward.
                NvtxScopedRange range("Speculative_Target_Verify_Fwd");

                CUDA_TRY(target_fwd_timer_.Start(*stream_));
                CUDA_TRY(target_session_->ForwardTargetVerificationFromDevice(
                    bonus_token, z_draft_proposals_.data(), cur_k, verified_kv_len));
                CUDA_TRY(target_fwd_timer_.Stop(*stream_));
            }

            // Enqueue parallel Target ArgMax + Warp-Ballot Verification on the GPU
            auto* verify_res_ptr = z_verify_result_raw_.data();
            const auto& target_cfg = target_session_->GetConfig();
            {
                // Label GPU verification kernel(s).
                NvtxScopedRange range("Speculative_GPU_Verify");

                CUDA_TRY(verify_timer_.Start(*stream_));
                if (sampling.IsGreedy()) {
                    CUDA_TRY(VerifySpeculativeStep(target_session_->GetDeviceLogitsPtr(),
                                                   target_cfg.vocab_size,
                                                   target_cfg.vocab_size_padded,
                                                   z_draft_proposals_.data(),
                                                   cur_k,
                                                   d_target_choices_scratch_.data(),
                                                   verify_res_ptr,
                                                   *stream_));
                } else {
                    const bool has_stoch_scratch =
                        (prob_vocab_size_ >= target_cfg.vocab_size) &&
                        (d_target_probs_.size() >= static_cast<size_t>(cur_k + 1) * target_cfg.vocab_size) &&
                        (d_accept_flags_.size() >= static_cast<size_t>(cur_k));
                    if (!has_stoch_scratch) {
                        CUDA_GENERAL_ERROR("Stochastic verification scratch buffers not allocated for cur_k");
                    }
                    if (draft_session_->GetConfig().vocab_size != target_cfg.vocab_size) {
                        CUDA_GENERAL_ERROR("Stochastic verification needs draft and target vocabs alignment");
                    }
                    CUDA_TRY(VerifySpeculativeStepStochastic(
                        target_session_->GetDeviceLogitsPtr(),
                        target_cfg.vocab_size,
                        target_cfg.vocab_size_padded,
                        z_draft_proposals_.data(),
                        used_ngram_step ? nullptr : d_draft_probs_.data(),
                        /*is_ngram_draft=*/used_ngram_step,
                        cur_k,
                        sampling,
                        rng_step_counter_++,
                        d_target_probs_.data(),
                        d_accept_flags_.data(),
                        d_target_choices_scratch_.data(),
                        verify_res_ptr,
                        *stream_));
                }
                CUDA_TRY(verify_timer_.Stop(*stream_));
            }
            {
                // Label sync.
                NvtxScopedRange range("Speculative_GPU_Sync");

                // SINGLE STREAM SYNCHRONIZATION FOR THE ENTIRE SPECULATIVE STEP!
                CUDA_TRY(cudaStreamSynchronize(*stream_));
            }
            if (!used_ngram_step) {
                float dfwd_ms = 0.0f;
                CUDA_TRY(draft_fwd_timer_.ElapsedMs(dfwd_ms, false));
                result.draft_forward_ms += dfwd_ms;
            }

            float tfwd_ms = 0.0f;
            float ver_ms = 0.0f;
            CUDA_TRY(target_fwd_timer_.ElapsedMs(tfwd_ms, false));
            CUDA_TRY(verify_timer_.ElapsedMs(ver_ms, false));
            result.target_forward_ms += tfwd_ms;
            result.sample_d2h_ms += ver_ms;

            // Read verified tokens from mapped ZeroCopy memory
            const int32_t gpu_accepted = verify_res_ptr->n_accepted;
            next_bonus_token = verify_res_ptr->next_bonus_token;

            if (!CommitSpeculativeStep(gpu_accepted,
                                       cur_k,
                                       verify_res_ptr->accepted_tokens,
                                       next_bonus_token,
                                       used_ngram_step,
                                       max_new_tokens,
                                       stop_on_eos,
                                       pre_drafter,
                                       verified_kv_len,
                                       bonus_token,
                                       result)) {
                break;
            }
        } else {
            // Standard CPU verification path
            std::vector<int32_t> draft_proposals;
            std::vector<std::vector<double>> draft_probs;
            CUDA_TRY(DraftProposalsCpu(cur_k, verified_kv_len, used_ngram_step, sampling,
                                       pre_drafter, catchup_tokens, draft_proposals, draft_probs,
                                       stage_sw, result));

            std::vector<int32_t> accepted_tokens;
            int32_t cpu_accepted = 0;
            CUDA_TRY(VerifyProposalsCpu(cur_k, verified_kv_len, bonus_token, used_ngram_step,
                                        sampling, draft_proposals, draft_probs,
                                        accepted_tokens, cpu_accepted, next_bonus_token,
                                        stage_sw, result));

            if (!CommitSpeculativeStep(cpu_accepted,
                                       cur_k,
                                       accepted_tokens.data(),
                                       next_bonus_token,
                                       used_ngram_step,
                                       max_new_tokens,
                                       stop_on_eos,
                                       pre_drafter,
                                       verified_kv_len,
                                       bonus_token,
                                       result)) {
                break;
            }
        }
        // bonus_token = next_bonus_token;
    }

    result.elapsed_seconds = wall_sw.StopSeconds();
    result.decode_ms = (result.elapsed_seconds * 1000.0) - result.prefill_ms;
    result.tokens_per_sec = static_cast<double>(result.output_tokens.size()) /
                            result.elapsed_seconds;
    result.decode_tokens_per_sec = (result.decode_ms > 0.0)
                                       ? (static_cast<double>(result.output_tokens.size() - 1) *
                                          1000.0 / result.decode_ms)
                                       : result.tokens_per_sec;
    result.ms_per_token = (result.elapsed_seconds * 1000.0) /
                          std::max<size_t>(1, result.output_tokens.size());
    result.ms_per_step = (result.elapsed_seconds * 1000.0) /
                         std::max(1, result.total_steps);
    result.acceptance_rate_pct = (result.drafted_tokens > 0)
                                     ? (100.0 * result.accepted_tokens / result.drafted_tokens)
                                     : 0.0;
    result.tokens_per_step = static_cast<double>(result.output_tokens.size()) /
                             std::max(1, result.total_steps);

    result.PrintReport(std::cout);
    return CudaError();
}

} // namespace mespdec
