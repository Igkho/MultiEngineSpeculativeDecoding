#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "helpers.h"

namespace mespdec {

// Zero-dependency Qwen2.5 / GPT-2 Byte-Level BPE Tokenizer & Detokenizer
class Tokenizer {
public:
    // Qwen2.5 Special Token IDs
    static constexpr int32_t kEndOfTextId = 151643; // <|endoftext|>
    static constexpr int32_t kImStartId   = 151644; // <|im_start|>
    static constexpr int32_t kImEndId     = 151645; // <|im_end|>
    static constexpr int32_t kNewlineId   = 198;    // \n

    Tokenizer() = default;
    ~Tokenizer() = default;

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    // Loads vocab.json and merges.txt from the HuggingFace model directory
    cuda::CudaError Initialize(const std::filesystem::path& tokenizer_dir);

    // Encodes raw UTF-8 text into token IDs using Byte-Level BPE
    cuda::CudaError Encode(const std::string& text, std::vector<int32_t>& out_tokens) const;

    // Wraps a user prompt in Qwen2.5's ChatML template and encodes it into token IDs:
    // <|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n
    cuda::CudaError EncodeChatPrompt(const std::string& user_prompt,
                                     std::vector<int32_t>& out_tokens,
                                     const std::string& system_prompt = "You are a helpful assistant.") const;

    // Converts generated token IDs back into a readable UTF-8 string
    std::string Detokenize(const std::vector<int32_t>& tokens, bool skip_special_tokens = true) const;

    bool IsInitialized() const noexcept { return initialized_; }

private:
    struct PairHash {
        size_t operator()(const std::pair<std::string, std::string>& p) const noexcept {
            size_t h1 = std::hash<std::string>{}(p.first);
            size_t h2 = std::hash<std::string>{}(p.second);
            return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
        }
    };

    void InitByteUnicodeTables();
    cuda::CudaError LoadVocabJson(const std::filesystem::path& vocab_path);
    cuda::CudaError LoadMergesTxt(const std::filesystem::path& merges_path);

    std::vector<std::string> PreTokenize(const std::string& text) const;
    std::vector<std::string> BpeMerge(const std::vector<std::string>& word_pieces) const;

    bool initialized_ = false;

    // Bijective GPT-2 byte (0..255) <-> UTF-8 encoded Unicode character tables
    std::string byte_to_unicode_[256];
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

    // Forward and reverse vocabulary tables
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<int32_t, std::string> id_to_bytes_;

    // BPE merge priority ranks: (first, second) -> rank
    std::unordered_map<std::pair<std::string, std::string>, int32_t, PairHash> bpe_ranks_;
};

} // namespace mespdec
