#pragma once
#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "Tokenizer.h"
#include "helpers.h"
#include "macros.h"

namespace mespdec {

namespace fs = std::filesystem;

class TokenizerTest : public ::testing::Test {
protected:
    fs::path temp_tok_dir_;

    void SetUp() override {
        temp_tok_dir_ = fs::current_path() / "test_temp_tokenizer";
        if (fs::exists(temp_tok_dir_)) {
            fs::remove_all(temp_tok_dir_);
        }
        fs::create_directories(temp_tok_dir_);
    }

    void TearDown() override {
        if (fs::exists(temp_tok_dir_)) {
            fs::remove_all(temp_tok_dir_);
        }
    }

    // Creates a self-contained GPT-2 / Qwen2.5 Byte-Level BPE vocab.json and merges.txt
    // Note: in GPT-2 byte-to-unicode, byte 32 (' ') maps to U+0120 ("Ġ" = \xC4\xA0)
    // and byte 10 ('\n') maps to U+010A ("Ċ" = \xC4\x8A).
    void WriteSyntheticTokenizerFiles() {
        std::ofstream vocab(temp_tok_dir_ / "vocab.json", std::ios::binary);
        vocab << R"({
  "\u010a": 198,
  "\u0120": 220,
  "H": 39,
  "e": 68,
  "l": 75,
  "o": 78,
  "He": 1000,
  "ll": 1001,
  "llo": 1002,
  "Hello": 1003,
  "\u0120w": 1004,
  "o": 78,
  "r": 81,
  "d": 67,
  "or": 1005,
  "ld": 1006,
  "\u0120wor": 1007,
  "\u0120world": 1008,
  "1": 16,
  "7": 22,
  "+": 10,
  "++": 1009,
  "s": 82,
  "y": 88,
  "t": 83,
  "m": 76,
  "u": 84,
  "a": 64,
  "i": 72,
  "n": 77,
  "system": 2000,
  "user": 2001,
  "assistant": 2002,
  "<|endoftext|>": 151643,
  "<|im_start|>": 151644,
  "<|im_end|>": 151645
})";
        vocab.close();

        std::ofstream merges(temp_tok_dir_ / "merges.txt", std::ios::binary);
        merges << "#version: 0.2\n"
               << "H e\n"
               << "l l\n"
               << "ll o\n"
               << "He llo\n"
               << "\xC4\xA0 w\n"
               << "o r\n"
               << "l d\n"
               << "\xC4\xA0w or\n"
               << "\xC4\xA0wor ld\n"
               << "+ +\n";
        merges.close();
    }
};

TEST_F(TokenizerTest, FailsBeforeInitialization) {
    Tokenizer tok;
    EXPECT_FALSE(tok.IsInitialized());

    std::vector<int32_t> ids;
    cuda::CudaError err = tok.Encode("test", ids);
    EXPECT_TRUE(cuda::CudaError::IsFailure(err));
}

TEST_F(TokenizerTest, FailsOnMissingDirectory) {
    Tokenizer tok;
    cuda::CudaError err = tok.Initialize(temp_tok_dir_ / "non_existent_subdir");
    EXPECT_TRUE(cuda::CudaError::IsFailure(err));
    EXPECT_FALSE(tok.IsInitialized());
}

TEST_F(TokenizerTest, SyntheticBpeEncodeAndDetokenizeRoundTrip) {
    WriteSyntheticTokenizerFiles();

    Tokenizer tok;
    ASSERT_CUDA_SUCCESS(tok.Initialize(temp_tok_dir_));
    EXPECT_TRUE(tok.IsInitialized());

    // 1. Test BPE merge priority ("Hello world" -> [1003, 1008])
    std::vector<int32_t> tokens;
    ASSERT_CUDA_SUCCESS(tok.Encode("Hello world", tokens));
    std::vector<int32_t> expected = {1003, 1008};
    EXPECT_EQ(tokens, expected);

    // 2. Test Detokenize round-trip
    std::string decoded = tok.Detokenize(tokens);
    EXPECT_EQ(decoded, "Hello world");

    // 3. Test Qwen2.5 single-digit splitting rule (\p{N}: "17" -> ['1', '7'] -> [16, 22])
    std::vector<int32_t> digit_tokens;
    ASSERT_CUDA_SUCCESS(tok.Encode("17++", digit_tokens));
    std::vector<int32_t> expected_digits = {16, 22, 1009};
    EXPECT_EQ(digit_tokens, expected_digits);
    EXPECT_EQ(tok.Detokenize(digit_tokens), "17++");
}

TEST_F(TokenizerTest, DetokenizeSkipsSpecialTokensByDefault) {
    WriteSyntheticTokenizerFiles();

    Tokenizer tok;
    ASSERT_CUDA_SUCCESS(tok.Initialize(temp_tok_dir_));

    std::vector<int32_t> seq = {
        Tokenizer::kImStartId, 1003, 1008, Tokenizer::kImEndId, Tokenizer::kEndOfTextId
    };

    EXPECT_EQ(tok.Detokenize(seq, /*skip_special_tokens=*/true), "Hello world");
    EXPECT_NE(tok.Detokenize(seq, /*skip_special_tokens=*/false).find("<|im_start|>"),
              std::string::npos);
}

TEST_F(TokenizerTest, RealQwen25TokenizerChatMlAndCodeRoundTrip) {
    if (!g_tokenizer_available) {
        GTEST_SKIP() << "Qwen2.5 HF tokenizer directory not available; skipping real-vocab test.";
    }

    Tokenizer tok;
    ASSERT_CUDA_SUCCESS(tok.Initialize(g_test_tokenizer_dir));
    ASSERT_TRUE(tok.IsInitialized());

    // Verify exact 33-token ChatML prompt from benchmark specification
    const std::string prompt = "Write a C++17 RAII wrapper for a CUDA stream:";
    std::vector<int32_t> chat_tokens;
    ASSERT_CUDA_SUCCESS(tok.EncodeChatPrompt(prompt, chat_tokens));

    EXPECT_EQ(chat_tokens.size(), 33u);
    EXPECT_EQ(chat_tokens.front(), Tokenizer::kImStartId);

    // Verify lossless Encode -> Detokenize round-trip on C++17 / CUDA code
    const std::string cpp_snippet =
        "struct CudaStream {\n"
        "    cudaStream_t stream = nullptr;\n"
        "    ~CudaStream() noexcept { if (stream) cudaStreamDestroy(stream); }\n"
        "};\n";
    std::vector<int32_t> code_ids;
    ASSERT_CUDA_SUCCESS(tok.Encode(cpp_snippet, code_ids));
    EXPECT_FALSE(code_ids.empty());
    EXPECT_EQ(tok.Detokenize(code_ids), cpp_snippet);
}

} // namespace mespdec
