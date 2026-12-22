#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "CLI/CLI.hpp"

#include "Block.h"
#include "SpeculativeEngine.h"
#include "Tokenizer.h"
#include "helpers.h"

namespace fs = std::filesystem;
using namespace cuda;
using namespace mespdec;

constexpr const char* TOOL_VERSION = "1.0.0";

int main(int argc, char** argv) {
    CLI::App app{"Multi-Engine Speculative Decoding Tool"};
    app.set_version_flag("-v,--version", std::string(TOOL_VERSION));

    std::string enginePath;
    app.add_option("-e,--engine", enginePath, "Path to the main (Target) engine")
        ->required()
        ->check(CLI::ExistingFile);

    std::string draftPath;
    app.add_option("-d,--draft", draftPath, "Path to the Draft engine")
        ->required()
        ->check(CLI::ExistingFile);

    std::string outputPath;
    app.add_option("-o,--output", outputPath, "Path to output folder")
        ->required();

    // Execution mode selector (1: draft, 2: target, 3: spec, or all)
    std::string mode = "all";
    app.add_option("-m,--mode", mode, "Execution mode: draft | target | spec | all")
        ->default_val("all")
        ->check(CLI::IsMember({"draft", "target", "spec", "all"}));

    std::string tokenizerDir = "/workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct";
    app.add_option("-t,--tokenizer", tokenizerDir, "Path to HF tokenizer directory (for vocab.json)");

    std::string promptText = "Write a C++17 RAII wrapper for a CUDA stream:";
    app.add_option("-p,--prompt", promptText, "User prompt text to generate from")
        ->default_val(promptText);

    int32_t maxOutputLen = 256;
    app.add_option("--max-len", maxOutputLen, "Maximum number of new tokens to generate")
        ->default_val(256);

    int32_t draftK = 5;
    app.add_option("-k,--draft-k", draftK, "Number of draft tokens per speculative step")
        ->default_val(5);

    bool stopOnEos = false;
    app.add_flag("--stop-on-eos", stopOnEos, "Stop generation when EOS (<|im_end|>) token is emitted");

    bool useGpuVerify = false;
    app.add_flag("-g,--gpu-verify,!--no-gpu-verify", useGpuVerify,
                 "Use custom CUDA VerificationKernels.cu and fused 2-token Draft catch-up");

    NGramConfig ngramCfg{};
    app.add_flag("--ngram,!--no-ngram", ngramCfg.enabled,
                 "Enable CPU Prompt-Lookup / N-Gram Pre-Drafter (default: disabled)");
    app.add_option("--ngram-min", ngramCfg.min_ngram, "Minimum N-gram suffix match length")
        ->default_val(3);
    app.add_option("--ngram-max", ngramCfg.max_ngram, "Maximum N-gram suffix match length")
        ->default_val(4);

    SamplingParams sampling{};
    app.add_option("--temperature", sampling.temperature,
                   "Sampling temperature (<= 0 for greedy ArgMax)")
        ->default_val(0.0f)
        ->check(CLI::NonNegativeNumber);
    app.add_option("--top-p", sampling.top_p,
                   "Nucleus sampling probability threshold in (0, 1]")
        ->default_val(1.0f)
        ->check(CLI::Range(1e-6f, 1.0f));
    app.add_option("--top-k", sampling.top_k,
                   "Top-K vocabulary truncation (0 disables, 1 forces greedy)")
        ->default_val(0)
        ->check(CLI::NonNegativeNumber);
    app.add_option("--seed", sampling.seed,
                   "Deterministic Philox4x32 RNG seed for GPU sampling")
        ->default_val(42ULL);

    CLI11_PARSE(app, argc, argv);

    fs::create_directories(outputPath);

    Tokenizer tokenizer; // Instantiate modular Tokenizer/Detokenizer
    CUDA_CALL(tokenizer.Initialize(tokenizerDir)); // Load vocab.json and merges.txt

    // Dynamic token ID buffer for the prompt
    std::vector<int32_t> prompt_tokens;
    // Encode CLI prompt with Qwen2.5 ChatML template
    CUDA_CALL(tokenizer.EncodeChatPrompt(promptText, prompt_tokens));
    // Log prompt and token count
    std::cout << "[Prompt] \"" << promptText << "\" (" << prompt_tokens.size() << " tokens)\n";

    SpeculativeEngine spec_engine;
    std::string target_to_load = (mode == "draft") ? "" : enginePath;
    std::string draft_to_load  = (mode == "target") ? "" : draftPath;

    CUDA_CALL(spec_engine.Initialize(target_to_load, draft_to_load));

    double target_baseline_tok_s = 0.0;

    auto save_and_print = [&](const std::string& name, const GenerationResult& res) {
        std::string text = tokenizer.Detokenize(res.output_tokens);
        std::cout << "Output [" << name << "]:\n" << text << "\n"
                  << "------------------------------------------------------------\n";
        std::ofstream ofs(fs::path(outputPath) / (name + "_output.txt"));
        res.PrintReport(ofs, target_baseline_tok_s);
        ofs << "\nOutput [" << name << "]:\n" << text << "\n";
    };

    if (mode == "draft" || mode == "all") {
        GenerationResult res;
        CUDA_CALL(spec_engine.RunDraftOnly(prompt_tokens, maxOutputLen,
                                           res, stopOnEos, useGpuVerify, sampling));
        save_and_print("1_draft_only", res);
    }

    if (mode == "target" || mode == "all") {
        GenerationResult res;
        CUDA_CALL(spec_engine.RunTargetOnly(prompt_tokens, maxOutputLen,
                                            res, stopOnEos, useGpuVerify, sampling));
        target_baseline_tok_s = res.tokens_per_sec;
        save_and_print("2_target_only", res);
    }

    if (mode == "spec" || mode == "all") {
        GenerationResult res;
        CUDA_CALL(spec_engine.RunSpeculative(prompt_tokens, maxOutputLen, draftK,
                                             res, stopOnEos, useGpuVerify, ngramCfg, sampling));
        if (target_baseline_tok_s > 0.0) {
            std::cout << "[Comparison] Speculative vs Target-Only Speedup: "
                      << (res.tokens_per_sec / target_baseline_tok_s) << "x\n";
        }
        save_and_print("3_speculative", res);
    }

    return 0;
}
