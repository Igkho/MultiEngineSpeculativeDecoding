#include "Tokenizer.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <nlohmann/json.hpp>


using namespace cuda;

namespace mespdec {

namespace {

// Encodes a Unicode codepoint (<= 0xFFFF) into a UTF-8 std::string
std::string CodepointToUtf8(uint32_t cp) {
    std::string out;
    if (cp <= 0x7F) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(static_cast<char>(0xC0 | ((cp >> 6) & 0x1F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(static_cast<char>(0xE0 | ((cp >> 12) & 0x0F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Decodes the next UTF-8 codepoint from str starting at index idx, advancing idx
uint32_t NextUtf8Codepoint(const std::string& str, size_t& idx) {
    uint8_t c0 = static_cast<uint8_t>(str[idx++]);
    if ((c0 & 0x80) == 0) {
        return c0;
    }
    if ((c0 & 0xE0) == 0xC0 && idx < str.size()) {
        uint8_t c1 = static_cast<uint8_t>(str[idx++]);
        return ((c0 & 0x1F) << 6) | (c1 & 0x3F);
    }
    if ((c0 & 0xF0) == 0xE0 && idx + 1 < str.size()) {
        uint8_t c1 = static_cast<uint8_t>(str[idx++]);
        uint8_t c2 = static_cast<uint8_t>(str[idx++]);
        return ((c0 & 0x0F) << 12) | ((c1 & 0x3F) << 6) | (c2 & 0x3F);
    }
    if ((c0 & 0xF8) == 0xF0 && idx + 2 < str.size()) {
        uint8_t c1 = static_cast<uint8_t>(str[idx++]);
        uint8_t c2 = static_cast<uint8_t>(str[idx++]);
        uint8_t c3 = static_cast<uint8_t>(str[idx++]);
        return ((c0 & 0x07) << 18) | ((c1 & 0x3F) << 12) | ((c2 & 0x3F) << 6) | (c3 & 0x3F);
    }
    return c0;
}

} // namespace

void Tokenizer::InitByteUnicodeTables() {
    unicode_to_byte_.clear();
    bool is_direct[256] = {false};

    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;

    uint32_t next_extra_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : next_extra_cp++;
        byte_to_unicode_[b] = CodepointToUtf8(cp);
        unicode_to_byte_[cp] = static_cast<uint8_t>(b);
    }
}

CudaError Tokenizer::Initialize(const std::filesystem::path& tokenizer_dir) {
    InitByteUnicodeTables();
    token_to_id_.clear();
    id_to_bytes_.clear();
    bpe_ranks_.clear();

    auto vocab_path = tokenizer_dir / "vocab.json";
    auto merges_path = tokenizer_dir / "merges.txt";

    CUDA_TRY(LoadVocabJson(vocab_path));
    CUDA_TRY(LoadMergesTxt(merges_path));

    initialized_ = true;
    std::cout << "[Tokenizer] Loaded " << token_to_id_.size() << " vocab entries and "
              << bpe_ranks_.size() << " BPE merges from " << tokenizer_dir.string() << "\n";
    return CudaError();
}

CudaError Tokenizer::LoadVocabJson(const std::filesystem::path& vocab_path) {
    std::ifstream ifs(vocab_path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        CUDA_GENERAL_ERROR("Could not open vocab.json at: " + vocab_path.string());
    }

    nlohmann::json vocab_json;
    try {
        ifs >> vocab_json;
    } catch (const std::exception& e) {
        CUDA_GENERAL_ERROR(std::string("JSON parse error in vocab.json: ") + e.what());
    }

    token_to_id_.reserve(vocab_json.size());
    id_to_bytes_.reserve(vocab_json.size());

    for (const auto& [key, val] : vocab_json.items()) {
        int32_t id = val.get<int32_t>();
        token_to_id_[key] = id;

        // Convert GPT-2 unicode characters back to raw UTF-8 bytes
        std::string raw_bytes;
        size_t k_idx = 0;
        while (k_idx < key.size()) {
            uint32_t cp = NextUtf8Codepoint(key, k_idx);
            auto it = unicode_to_byte_.find(cp);
            if (it != unicode_to_byte_.end()) {
                raw_bytes.push_back(static_cast<char>(it->second));
            } else {
                raw_bytes += CodepointToUtf8(cp);
            }
        }
        id_to_bytes_[id] = std::move(raw_bytes);
    }
    if (token_to_id_.empty()) {
        CUDA_GENERAL_ERROR("Parsed 0 tokens from " + vocab_path.string());
    }
    return CudaError();
}

CudaError Tokenizer::LoadMergesTxt(const std::filesystem::path& merges_path) {
    std::ifstream ifs(merges_path);
    if (!ifs.is_open()) {
        std::cerr << "[Tokenizer] Warning: merges.txt not found at " << merges_path.string()
                  << ". Falling back to greedy longest-match tokenization.\n";
        return CudaError();
    }

    bpe_ranks_.reserve(152000);
    std::string line;
    int32_t rank = 0;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        size_t space_pos = line.find(' ');
        if (space_pos == std::string::npos) continue;

        std::string first = line.substr(0, space_pos);
        std::string second = line.substr(space_pos + 1);
        if (!second.empty() && second.back() == '\r') {
            second.pop_back();
        }
        bpe_ranks_[{std::move(first), std::move(second)}] = rank++;
    }
    return CudaError();
}

std::vector<std::string> Tokenizer::PreTokenize(const std::string& text) const {
    std::vector<std::string> chunks;
    size_t i = 0;
    const size_t n = text.size();

    auto is_letter = [](unsigned char c) { return std::isalpha(c) != 0 || (c >= 0x80); };
    auto is_digit  = [](unsigned char c) { return std::isdigit(c) != 0; };
    auto is_space  = [](unsigned char c) { return std::isspace(c) != 0; };
    auto is_newline = [](unsigned char c) { return c == '\n' || c == '\r'; };

    while (i < n) {
        unsigned char c = static_cast<unsigned char>(text[i]);

        // 1. Single digit (Qwen2.5 \p{N} rule: digits are never merged together)
        if (is_digit(c)) {
            chunks.emplace_back(1, text[i++]);
            continue;
        }

        // 2. Optional single space followed by letters (e.g., " Write", " RAII")
        if ((c == ' ' && i + 1 < n && is_letter(static_cast<unsigned char>(text[i + 1]))) || is_letter(c)) {
            size_t start = i++;
            while (i < n && is_letter(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 3. Optional single space followed by punctuation/operators (e.g., "++", " :", " != ")
        if ((c == ' ' && i + 1 < n && !is_space(static_cast<unsigned char>(text[i + 1])) &&
             !is_letter(static_cast<unsigned char>(text[i + 1])) && !is_digit(static_cast<unsigned char>(text[i + 1]))) ||
            (!is_space(c) && !is_letter(c) && !is_digit(c))) {
            size_t start = i++;
            while (i < n) {
                unsigned char nc = static_cast<unsigned char>(text[i]);
                if (is_space(nc) || is_letter(nc) || is_digit(nc)) break;
                ++i;
            }
            while (i < n && is_newline(static_cast<unsigned char>(text[i]))) {
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        // 4. Whitespace and newline runs
        if (is_space(c)) {
            size_t start = i++;
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) {
                // Stop before a space that precedes a word/punctuation if we haven't hit a newline
                if (text[i] == ' ' && !is_newline(static_cast<unsigned char>(text[i - 1])) &&
                    i + 1 < n && !is_space(static_cast<unsigned char>(text[i + 1])) &&
                    !is_digit(static_cast<unsigned char>(text[i + 1]))) {
                    break;
                }
                ++i;
            }
            chunks.push_back(text.substr(start, i - start));
            continue;
        }

        chunks.emplace_back(1, text[i++]);
    }
    return chunks;
}

std::vector<std::string> Tokenizer::BpeMerge(const std::vector<std::string>& word_pieces) const {
    if (word_pieces.size() <= 1 || bpe_ranks_.empty()) {
        return word_pieces;
    }

    std::vector<std::string> word = word_pieces;
    while (word.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_idx = 0;
        bool found = false;

        for (size_t i = 0; i + 1 < word.size(); ++i) {
            auto it = bpe_ranks_.find({word[i], word[i + 1]});
            if (it != bpe_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
                found = true;
            }
        }

        if (!found) break;

        std::string merged = word[best_idx] + word[best_idx + 1];
        std::vector<std::string> next_word;
        next_word.reserve(word.size() - 1);

        size_t i = 0;
        while (i < word.size()) {
            if (i + 1 < word.size() && word[i] == word[best_idx] && word[i + 1] == word[best_idx + 1]) {
                next_word.push_back(merged);
                i += 2;
            } else {
                next_word.push_back(std::move(word[i]));
                ++i;
            }
        }
        word = std::move(next_word);
    }
    return word;
}

CudaError Tokenizer::Encode(const std::string& text, std::vector<int32_t>& out_tokens) const {
    if (!initialized_) {
        CUDA_GENERAL_ERROR("Tokenizer is not initialized");
    }
    out_tokens.clear();
    if (text.empty()) return CudaError();

    auto chunks = PreTokenize(text);
    for (const auto& chunk : chunks) {
        std::vector<std::string> bpe_symbols;
        bpe_symbols.reserve(chunk.size());
        for (unsigned char b : chunk) {
            bpe_symbols.push_back(byte_to_unicode_[b]);
        }

        auto merged = BpeMerge(bpe_symbols);
        for (const auto& sym : merged) {
            auto it = token_to_id_.find(sym);
            if (it != token_to_id_.end()) {
                out_tokens.push_back(it->second);
            } else {
                // Byte-level fallback if merges.txt was not present
                for (unsigned char b : chunk) {
                    auto bit = token_to_id_.find(byte_to_unicode_[b]);
                    if (bit != token_to_id_.end()) {
                        out_tokens.push_back(bit->second);
                    }
                }
                break;
            }
        }
    }
    return CudaError();
}

CudaError Tokenizer::EncodeChatPrompt(const std::string& user_prompt,
                                      std::vector<int32_t>& out_tokens,
                                      const std::string& system_prompt) const {
    if (!initialized_) {
        CUDA_GENERAL_ERROR("Tokenizer is not initialized");
    }
    out_tokens.clear();

    auto append_segment = [&](const std::string& seg) -> CudaError {
        std::vector<int32_t> seg_tokens;
        CUDA_TRY(Encode(seg, seg_tokens));
        out_tokens.insert(out_tokens.end(), seg_tokens.begin(), seg_tokens.end());
        return CudaError();
    };

    // <|im_start|>system\n{system_prompt}<|im_end|>\n
    out_tokens.push_back(kImStartId);
    CUDA_TRY(append_segment("system\n" + system_prompt));
    out_tokens.push_back(kImEndId);
    out_tokens.push_back(kNewlineId);

    // <|im_start|>user\n{user_prompt}<|im_end|>\n
    out_tokens.push_back(kImStartId);
    CUDA_TRY(append_segment("user\n" + user_prompt));
    out_tokens.push_back(kImEndId);
    out_tokens.push_back(kNewlineId);

    // <|im_start|>assistant\n
    out_tokens.push_back(kImStartId);
    CUDA_TRY(append_segment("assistant\n"));

    return CudaError();
}

std::string Tokenizer::Detokenize(const std::vector<int32_t>& tokens, bool skip_special_tokens) const {
    if (!initialized_ || id_to_bytes_.empty()) {
        std::stringstream ss;
        for (size_t i = 0; i < tokens.size(); ++i) {
            ss << tokens[i] << (i + 1 < tokens.size() ? " " : "");
        }
        return ss.str();
    }

    std::string text;
    for (int32_t t : tokens) {
        if (skip_special_tokens && (t == kEndOfTextId || t == kImStartId || t == kImEndId)) {
            continue;
        }
        auto it = id_to_bytes_.find(t);
        if (it != id_to_bytes_.end()) {
            text += it->second;
        }
    }
    return text;
}

} // namespace mespdec
