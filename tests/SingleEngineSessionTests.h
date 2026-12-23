#pragma once
#include <gtest/gtest.h>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "Block.h"
#include "SingleEngineSession.h"
#include "macros.h"

namespace mespdec {

namespace fs = std::filesystem;

class SingleEngineSessionTest : public ::testing::Test {
protected:
    static TrtLogger logger_;
    static void* plugin_handle_;
    static bool plugins_initialized_;

    static void EnsureTrtLlmPluginsLoaded() {
        if (plugins_initialized_) return;
        initLibNvInferPlugins(&logger_, "");
        if (fs::exists(g_test_plugin_so_path)) {
            plugin_handle_ = dlopen(g_test_plugin_so_path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
            if (plugin_handle_) {
                using InitTrtLlmPluginsFn = bool (*)(void*, const char*);
                auto init_fn = reinterpret_cast<InitTrtLlmPluginsFn>(
                    dlsym(plugin_handle_, "initTrtLlmPlugins"));
                if (init_fn) {
                    init_fn(&logger_, "tensorrt_llm");
                    plugins_initialized_ = true;
                }
            }
        }
    }
};

TrtLogger SingleEngineSessionTest::logger_{};
void* SingleEngineSessionTest::plugin_handle_ = nullptr;
bool SingleEngineSessionTest::plugins_initialized_ = false;

TEST_F(SingleEngineSessionTest, FailsCleanlyOnUninitializedOrMissingEngine) {
    SingleEngineSession session;
    EXPECT_EQ(session.GetContextMemorySize(), 0u);

    // Binding workspace before Initialize must return a clean CudaError
    cuda::CudaError bind_err = session.BindSharedWorkspace(nullptr);
    EXPECT_TRUE(cuda::CudaError::IsFailure(bind_err));

    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    // Initializing with a non-existent engine file must return a clean CudaError
    cuda::CudaError init_err = session.Initialize(nullptr, "/non_existent_dir/rank0.engine", *stream, 8);
    EXPECT_TRUE(cuda::CudaError::IsFailure(init_err));
}

TEST_F(SingleEngineSessionTest, InitializesAndMatchesCpuVsGpuArgMaxBitExact) {
    // Prefer Draft 0.5B engine for fast unit test execution; fallback to Target engine
    std::string engine_path = g_draft_engine_available ? g_test_draft_engine_path
                            : (g_target_engine_available ? g_test_target_engine_path : "");
    if (engine_path.empty()) {
        GTEST_SKIP() << "No compiled TensorRT-LLM engine available; skipping hardware session test.";
    }

    EnsureTrtLlmPluginsLoaded();
    ASSERT_TRUE(plugins_initialized_) << "TensorRT-LLM plugin library could not be loaded.";

    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger_));
    ASSERT_NE(runtime, nullptr);

    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    SingleEngineSession session;
    ASSERT_CUDA_SUCCESS(session.Initialize(runtime.get(), engine_path, *stream, /*max_kv_blocks=*/16));

    // 1. Verify dynamic model name extraction (Point 1)
    std::string expected_dir_name = fs::weakly_canonical(engine_path).parent_path().filename().string();
    EXPECT_EQ(session.GetModelName(), expected_dir_name);

    // 2. Verify ground-truth engine config inspection
    const auto& cfg = session.GetConfig();
    EXPECT_GT(cfg.num_layers, 0);
    EXPECT_EQ(cfg.vocab_size, 151665);
    EXPECT_TRUE(cfg.vocab_size_padded == 151936 || cfg.vocab_size_padded == 152064);

    // 3. Allocate and bind shared scratchpad workspace
    cuda::Block<uint8_t> d_workspace;
    ASSERT_CUDA_SUCCESS(d_workspace.resize(session.GetContextMemorySize(), *stream));
    ASSERT_CUDA_SUCCESS(session.BindSharedWorkspace(d_workspace.data()));

    ASSERT_CUDA_SUCCESS(session.Reset());

    // 4. Run Context Prefill and verify CPU ArgMax vs GPU ArgMax bit-exactness
    std::vector<int32_t> prompt = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198};
    session.SetPromptLen(static_cast<int32_t>(prompt.size()));

    ASSERT_CUDA_SUCCESS(session.Forward(prompt, /*past_kv_len=*/0, /*is_context=*/true,
                                        /*num_logits_to_gather=*/1, /*use_gpu_prep=*/true));

    int32_t cpu_token = -1;
    int32_t gpu_token = -2;
    // ASSERT_CUDA_SUCCESS(session.ArgMaxToken(0, cpu_token, /*use_gpu=*/false));
    ASSERT_CUDA_SUCCESS(session.GetToken(0, cpu_token, /*use_gpu=*/false,
                                         SamplingParams::Greedy(), 0ULL));
    // ASSERT_CUDA_SUCCESS(session.ArgMaxToken(0, gpu_token, /*use_gpu=*/true));
    ASSERT_CUDA_SUCCESS(session.GetToken(0, gpu_token, /*use_gpu=*/true,
                                         SamplingParams::Greedy(), 0ULL));

    EXPECT_GE(gpu_token, 0);
    EXPECT_LT(gpu_token, cfg.vocab_size);
    EXPECT_EQ(cpu_token, gpu_token) << "GPU ArgMaxSingleRow must match CPU std::max_element bit-for-bit";

    // 5. Verify ForwardFromDeviceToken (1-token decode chaining)
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_tok;
    ASSERT_CUDA_SUCCESS(z_tok.assign({gpu_token}, *stream));
    ASSERT_CUDA_SUCCESS(session.ForwardFromDeviceToken(
        z_tok.data(), static_cast<int32_t>(prompt.size())));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream));
}

// Offline regression test for ParseConfigJson across TRT-LLM 0.12 / 1.2 config.json variants
TEST_F(SingleEngineSessionTest, ParseConfigJsonPreservesMaxDraftLenAcrossFormats) {
    fs::path tmp_dir = fs::current_path() / "test_temp_engine_cfg";
    fs::create_directories(tmp_dir);

    auto write_and_parse = [&](const std::string& filename, const std::string& json_body) {
        fs::path p = tmp_dir / filename;
        std::ofstream ofs(p);
        ofs << json_body;
        ofs.close();
        return SingleEngineSession::ParseConfigJson(p);
    };

    // Case 1: speculative_decoding_mode omitted (or integer enum != 0) must NOT clobber max_draft_len
    EngineModelConfig cfg_missing = write_and_parse("cfg_missing.json", R"({
        "pretrained_config": { "num_hidden_layers": 28, "hidden_size": 3584, "num_attention_heads": 28, "num_key_value_heads": 4 },
        "build_config": { "max_draft_len": 8, "max_seq_len": 4104, "plugin_config": { "tokens_per_block": 32, "use_paged_context_fmha": true } }
    })");
    EXPECT_EQ(cfg_missing.max_draft_len, 8);
    EXPECT_EQ(cfg_missing.head_size, 128);
    EXPECT_TRUE(cfg_missing.use_paged_context_fmha);

    // Case 2: integer speculative_decoding_mode == 1 (DRAFT_TOKENS_EXTERNAL enum) must preserve max_draft_len
    EngineModelConfig cfg_int = write_and_parse("cfg_int.json", R"({
        "build_config": { "speculative_decoding_mode": 1, "max_draft_len": 8 }
    })");
    EXPECT_EQ(cfg_int.max_draft_len, 8);

    // Case 3: explicit NONE / 0 must zero max_draft_len
    EngineModelConfig cfg_none = write_and_parse("cfg_none.json", R"({
        "build_config": { "speculative_decoding_mode": "NONE", "max_draft_len": 8 }
    })");
    EXPECT_EQ(cfg_none.max_draft_len, 0);

    fs::remove_all(tmp_dir);
}

// Validates dynamic tensor binding, zero unbound inputs, and multi-token Target verification
// (Directly covers the illegal memory access bug when MaxDraftLen was misparsed as 0)
TEST_F(SingleEngineSessionTest, TargetEngineDynamicBindingsAndMultiTokenVerification) {
    if (!g_target_engine_available) {
        GTEST_SKIP() << "Target speculative engine not available; skipping Target binding/verification test.";
    }

    EnsureTrtLlmPluginsLoaded();
    ASSERT_TRUE(plugins_initialized_);

    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger_));
    ASSERT_NE(runtime, nullptr);

    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    SingleEngineSession session;
    ASSERT_CUDA_SUCCESS(session.Initialize(runtime.get(), g_test_target_engine_path, *stream, /*max_kv_blocks=*/16));

    // 1. Dynamic binding verification: zero unbound inputs & valid speculative config
    EXPECT_GT(session.GetBoundInputCount(), 0u);
    EXPECT_TRUE(session.GetUnboundInputNames().empty()) << "All engine input tensors must be dynamically bound";
    EXPECT_GT(session.GetMaxProfile0Tokens(), 0);
    EXPECT_GT(session.GetConfig().max_draft_len, 0)
        << "Target engine must report MaxDraftLen > 0 so multi-row d_logits_ is allocated";

    cuda::Block<uint8_t> d_workspace;
    ASSERT_CUDA_SUCCESS(d_workspace.resize(session.GetContextMemorySize(), *stream));
    ASSERT_CUDA_SUCCESS(session.BindSharedWorkspace(d_workspace.data()));
    ASSERT_CUDA_SUCCESS(session.Reset());

    // 2. Context prefill
    std::vector<int32_t> prompt = {151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198};
    session.SetPromptLen(static_cast<int32_t>(prompt.size()));
    ASSERT_CUDA_SUCCESS(session.Forward(prompt, 0, /*is_context=*/true, 1, /*use_gpu_prep=*/true));

    int32_t bonus_token = -1;
    // ASSERT_CUDA_SUCCESS(session.ArgMaxToken(0, bonus_token, /*use_gpu=*/true));
    ASSERT_CUDA_SUCCESS(session.GetToken(0, bonus_token, /*use_gpu=*/true,
                                         SamplingParams::Greedy(), 0ULL));

    // 3. Multi-token Target verification + VerifySpeculativeStep (would fault if d_logits_ had only 1 row!)
    const int32_t test_k = std::min(6, session.GetConfig().max_draft_len);
    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_proposals;
    ASSERT_CUDA_SUCCESS(z_proposals.resize_fill(test_k, 198, *stream));

    cuda::Block<int32_t> d_choices_scratch;
    ASSERT_CUDA_SUCCESS(d_choices_scratch.resize(test_k + 1, *stream));

    cuda::TypedBlock<SpeculativeVerifyResult, cuda::MemoryType::ZeroCopy> z_verify_raw;
    ASSERT_CUDA_SUCCESS(z_verify_raw.resize(1, *stream));
    ASSERT_CUDA_SUCCESS(z_verify_raw.fill_zero(*stream));
    auto* verify_res = z_verify_raw.data();

    ASSERT_CUDA_SUCCESS(session.ForwardTargetVerificationFromDevice(
        bonus_token, z_proposals.data(), test_k, static_cast<int32_t>(prompt.size())));
    ASSERT_CUDA_SUCCESS(VerifySpeculativeStep(
        session.GetDeviceLogitsPtr(),
        session.GetConfig().vocab_size,
        session.GetConfig().vocab_size_padded,
        z_proposals.data(),
        test_k,
        d_choices_scratch.data(),
        verify_res,
        *stream));
    ASSERT_CUDA_SUCCESS(cudaStreamSynchronize(*stream));

    EXPECT_GE(verify_res->n_accepted, 0);
    EXPECT_LE(verify_res->n_accepted, test_k);
    EXPECT_GE(verify_res->next_bonus_token, 0);
    EXPECT_LT(verify_res->next_bonus_token, session.GetConfig().vocab_size);
}

// Verifies Draft engine (MaxDraftLen=0) rejects multi-token verification cleanly instead of OOB GPU write
TEST_F(SingleEngineSessionTest, DraftEngineRejectsOutOfBoundsVerificationCleanly) {
    if (!g_draft_engine_available) {
        GTEST_SKIP() << "Draft engine not available.";
    }

    EnsureTrtLlmPluginsLoaded();
    ASSERT_TRUE(plugins_initialized_);

    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger_));
    std::unique_ptr<cuda::CudaStream> stream;
    ASSERT_CUDA_SUCCESS(cuda::CudaStream::Create(stream, cudaStreamNonBlocking));

    SingleEngineSession session;
    ASSERT_CUDA_SUCCESS(session.Initialize(runtime.get(), g_test_draft_engine_path, *stream, 16));
    EXPECT_EQ(session.GetConfig().max_draft_len, 0);
    EXPECT_TRUE(session.GetUnboundInputNames().empty());

    cuda::Block<int32_t, cuda::MemoryType::ZeroCopy> z_proposals;
    ASSERT_CUDA_SUCCESS(z_proposals.resize_fill(4, 198, *stream));

    cuda::CudaError err = session.ForwardTargetVerificationFromDevice(198, z_proposals.data(), 4, 11);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err))
        << "Must return clean CudaError when cur_k exceeds engine MaxDraftLen";
}

} // namespace mespdec
