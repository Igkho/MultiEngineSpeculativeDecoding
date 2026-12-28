#include <gtest/gtest.h>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace mespdec {
    // Global configuration variables accessible by all test fixtures
    std::string g_test_target_engine_path = "";
    std::string g_test_draft_engine_path  = "";
    std::string g_test_tokenizer_dir      = "";
    std::string g_test_plugin_so_path     =
        "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so";

    bool g_target_engine_available = false;
    bool g_draft_engine_available  = false;
    bool g_tokenizer_available     = false;
} // namespace mespdec

// --- Low-Level Test Suites ---
#include "HelpersTests.h"
#include "BlockTests.h"
#include "PerformanceTimerTests.h"
#include "TokenizerTests.h"
#include "SamplingKernelsTests.h"
#include "SpeculativeVerifyKernelsTests.h"
#include "TensorPrepKernelsTests.h"
#include "NGramPreDrafterTests.h"
#include "SingleEngineSessionTests.h"
#include "SpeculativeEngineTests.h"
#include "CpuSamplingTests.h"

int main(int argc, char** argv) {
    // 1. Let GTest consume its own arguments (e.g., --gtest_filter)
    ::testing::InitGoogleTest(&argc, argv);

    // 2. Parse remaining CLI arguments for model/tokenizer paths
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if ((arg == "--engine" || arg == "-e") && i + 1 < argc) {
            mespdec::g_test_target_engine_path = argv[++i];
        } else if ((arg == "--draft" || arg == "-d") && i + 1 < argc) {
            mespdec::g_test_draft_engine_path = argv[++i];
        } else if ((arg == "--tokenizer" || arg == "-t") && i + 1 < argc) {
            mespdec::g_test_tokenizer_dir = argv[++i];
        } else if (arg == "--plugin" && i + 1 < argc) {
            mespdec::g_test_plugin_so_path = argv[++i];
        }
    }

    auto resolve_file = [](std::string& path_str, const std::vector<fs::path>& fallbacks) -> bool {
        if (!path_str.empty() && fs::exists(path_str)) {
            path_str = fs::absolute(path_str).string();
            return true;
        }
        for (const auto& p : fallbacks) {
            if (fs::exists(p)) {
                path_str = fs::absolute(p).string();
                return true;
            }
        }
        return false;
    };

    // 2b. Resolve TensorRT-LLM Plugin Library (python3.12 on x64, python3.10 on Jetson)
    resolve_file(
        mespdec::g_test_plugin_so_path,
        {
            "/usr/local/lib/python3.12/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so",
            "/usr/local/lib/python3.10/dist-packages/tensorrt_llm/libs/libnvinfer_plugin_tensorrt_llm.so",
            "/opt/tensorrt_llm/lib/libnvinfer_plugin_tensorrt_llm.so"
        });

    // 3. Resolve Tokenizer Directory (Injected or Fallback)
    mespdec::g_tokenizer_available = resolve_file(
        mespdec::g_test_tokenizer_dir,
        {
            "/workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct",
            "/workspace/data/models/hf/Qwen2.5-Coder-0.5B-Instruct",
            "models/hf/Qwen2.5-Coder-3B-Instruct",
            "../models/hf/Qwen2.5-Coder-3B-Instruct"
        });
    if (mespdec::g_tokenizer_available) {
        std::cout << "[Test Config] Found Qwen2.5 Tokenizer: " << mespdec::g_test_tokenizer_dir << "\n";
    } else {
        std::cerr << "[Test Config] INFO: HF Tokenizer dir not found. Real-model tokenizer tests will be skipped (synthetic BPE tests will still run).\n";
    }

    // 4. Resolve Draft Engine (0.5B INT8-WO preferred for fast session tests)
    mespdec::g_draft_engine_available = resolve_file(
        mespdec::g_test_draft_engine_path,
        {
            "/workspace/data/models/engines/qwen2.5-coder-0.5b-int8-wo/rank0.engine",
            "/workspace/data/models/engines/qwen2.5-coder-0.5b-fp16/rank0.engine",
            "models/engines/qwen2.5-coder-0.5b-int8-wo/rank0.engine"
        });
    if (mespdec::g_draft_engine_available) {
        std::cout << "[Test Config] Found Draft Engine: " << mespdec::g_test_draft_engine_path << "\n";
    }

    // 5. Resolve Target Engine (3B INT8-WO or 7B INT4-GPTQ)
    mespdec::g_target_engine_available = resolve_file(
        mespdec::g_test_target_engine_path,
        {
            "/workspace/data/models/engines/qwen2.5-coder-3b-int8-wo/rank0.engine",
            "/workspace/data/models/engines/qwen2.5-coder-7b-int4-gptq/rank0.engine",
            "models/engines/qwen2.5-coder-3b-int8-wo/rank0.engine"
        });
    if (mespdec::g_target_engine_available) {
        std::cout << "[Test Config] Found Target Engine: " << mespdec::g_test_target_engine_path << "\n";
    }

    return RUN_ALL_TESTS();
}
