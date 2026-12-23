#include "SingleEngineSession.h"

#include <algorithm>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <optional>
#include <unordered_set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <nlohmann/json.hpp>
#include <cmath>
#include "PhiloxRng.h"
#include <cfloat>

using namespace cuda;

namespace mespdec {

namespace {

// Zero-heap-allocation RAII read-only memory mapper for large .engine files.
// Crucial on Jetson Orin 8GB UMA so deserializing a 4GB engine does not allocate
// a duplicate 4GB std::vector<char> in shared physical RAM.
class MmapFileReader {
public:
    MmapFileReader() = default;
    ~MmapFileReader() noexcept { Close(); }

    MmapFileReader(const MmapFileReader&) = delete;
    MmapFileReader& operator=(const MmapFileReader&) = delete;

    CudaError Open(const std::filesystem::path& file_path) {
        Close();
        fd_ = ::open(file_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            CUDA_GENERAL_ERROR("Failed to open engine file: " + file_path.string());
        }

        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            Close();
            CUDA_GENERAL_ERROR("Failed to stat non-empty engine file: " + file_path.string());
        }
        size_ = static_cast<size_t>(st.st_size);

        mapped_ptr_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped_ptr_ == MAP_FAILED) {
            mapped_ptr_ = nullptr;
            Close();
            CUDA_GENERAL_ERROR("mmap failed for engine file: " + file_path.string());
        }

        // Hint Linux kernel to stream pages sequentially and drop them aggressively
        ::madvise(mapped_ptr_, size_, MADV_SEQUENTIAL);
        return CudaError();
    }

    void Close() noexcept {
        if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
            // Advise kernel it can reclaim clean page-cache pages immediately
            ::madvise(mapped_ptr_, size_, MADV_DONTNEED);
            ::munmap(mapped_ptr_, size_);
            mapped_ptr_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        size_ = 0;
    }

    const void* Data() const noexcept { return mapped_ptr_; }
    size_t Size() const noexcept { return size_; }

private:
    int fd_ = -1;
    void* mapped_ptr_ = nullptr;
    size_t size_ = 0;
};

// Recursively searches a JSON tree for an integer key (handles TRT-LLM's nested config.json)
std::optional<int32_t> FindJsonIntRecursive(const nlohmann::json& j, const std::string& key) {
    if (!j.is_object()) return std::nullopt;
    if (auto it = j.find(key); it != j.end() && it->is_number()) {
        return it->get<int32_t>();
    }
    for (const auto& [k, v] : j.items()) {
        if (v.is_object()) {
            if (auto res = FindJsonIntRecursive(v, key); res.has_value()) {
                return res;
            }
        }
    }
    return std::nullopt;
}

int32_t ExtractJsonInt(const nlohmann::json& j, const std::string& key, int32_t default_val) {
    auto res = FindJsonIntRecursive(j, key);
    return res.value_or(default_val);
}

// Recursively searches a JSON tree for a boolean key
std::optional<bool> FindJsonBoolRecursive(const nlohmann::json& j, const std::string& key) {
    if (!j.is_object()) return std::nullopt;
    if (auto it = j.find(key); it != j.end() && it->is_boolean()) {
        return it->get<bool>();
    }
    for (const auto& [k, v] : j.items()) {
        if (v.is_object()) {
            if (auto res = FindJsonBoolRecursive(v, key); res.has_value()) {
                return res;
            }
        }
    }
    return std::nullopt;
}

std::optional<std::string> FindJsonStringRecursive(const nlohmann::json& j, const std::string& key) {
    if (!j.is_object()) return std::nullopt;
    if (auto it = j.find(key); it != j.end() && it->is_string()) {
        return it->get<std::string>();
    }
    for (const auto& [k, v] : j.items()) {
        if (v.is_object()) {
            if (auto res = FindJsonStringRecursive(v, key); res.has_value()) {
                return res;
            }
        }
    }
    return std::nullopt;
}

} // namespace

// Promoted from anonymous namespace to SingleEngineSession::ParseConfigJson for unit testing
EngineModelConfig SingleEngineSession::ParseConfigJson(const std::filesystem::path& config_path) {
    EngineModelConfig cfg;
    std::ifstream ifs(config_path);
    if (!ifs.is_open()) {
        std::cerr << "[WARN] Could not open " << config_path << ", using default config values.\n";
        return cfg;
    }
    nlohmann::json content = nlohmann::json::parse(ifs, nullptr, /*allow_exceptions=*/false);
    if (content.is_discarded()) {
        std::cerr << "[WARN] Failed to parse JSON in " << config_path << "\n";
        return cfg;
    }
    cfg.num_layers        = ExtractJsonInt(content, "num_hidden_layers", cfg.num_layers);
    cfg.num_kv_heads      = ExtractJsonInt(content, "num_key_value_heads", cfg.num_kv_heads);
    cfg.head_size         = ExtractJsonInt(content, "head_size", 0);
    if (cfg.head_size <= 0) {
        int32_t hidden_size = ExtractJsonInt(content, "hidden_size", 0);
        int32_t num_q_heads = ExtractJsonInt(content, "num_attention_heads", 0);
        cfg.head_size = (hidden_size > 0 && num_q_heads > 0) ? (hidden_size / num_q_heads) : 64;
    }
    cfg.tokens_per_block  = ExtractJsonInt(content, "tokens_per_block", cfg.tokens_per_block);
    cfg.max_seq_len       = ExtractJsonInt(content, "max_seq_len", cfg.max_seq_len);
    cfg.max_draft_len     = ExtractJsonInt(content, "max_draft_len", cfg.max_draft_len);
    cfg.vocab_size        = ExtractJsonInt(content, "vocab_size", cfg.vocab_size);
    cfg.vocab_size_padded = ExtractJsonInt(content, "vocab_size_padded", cfg.vocab_size_padded);
    cfg.use_paged_context_fmha = FindJsonBoolRecursive(content,
                                                       "use_paged_context_fmha").value_or(false);

    // Only zero max_draft_len if the key is explicitly present AND equals NONE / 0 (never default missing to NONE!).
    if (auto spec_str = FindJsonStringRecursive(content, "speculative_decoding_mode");
        spec_str.has_value()) {
        if (*spec_str == "NONE" || *spec_str == "none" || *spec_str == "None") {
            cfg.max_draft_len = 0;
        }
    } else if (auto spec_int = FindJsonIntRecursive(content, "speculative_decoding_mode");
               spec_int.has_value()) {
        if (*spec_int == 0) {
            cfg.max_draft_len = 0;
        }
    }
    return cfg;
}

CudaError SingleEngineSession::Initialize(nvinfer1::IRuntime* runtime,
                                          const std::filesystem::path& engine_path,
                                          cudaStream_t stream,
                                          int32_t max_kv_blocks) {
    if (!runtime) {
        CUDA_GENERAL_ERROR("IRuntime pointer is null");
    }
    stream_ = stream;
    max_kv_blocks_ = max_kv_blocks;
    bound_input_count_ = 0;       // Reset binding telemetry
    unbound_input_names_.clear(); // Reset unbound list

    // Extract dynamic model label from the engine directory name
    // e.g., "/workspace/data/models/engines/qwen2.5-coder-7b-int4-gptq/rank0.engine"
    //    -> "qwen2.5-coder-7b-int4-gptq"
    std::filesystem::path norm_path = std::filesystem::weakly_canonical(engine_path);
    std::string parent_name = norm_path.parent_path().filename().string();
    if (!parent_name.empty() && parent_name != "." && parent_name != "/") {
        model_name_ = parent_name;
    } else {
        model_name_ = norm_path.filename().string();
    }

    // Parse config.json located in the same folder as rank0.engine
    auto config_path = engine_path.parent_path() / "config.json";
    cfg_ = ParseConfigJson(config_path);

    // Memory-map binary rank0.engine (zero heap duplication on Jetson UMA)
    MmapFileReader mmap_engine;
    CUDA_TRY(mmap_engine.Open(engine_path));

    // Deserialize ICudaEngine & immediately unmap the file when scope exits
    engine_.reset(runtime->deserializeCudaEngine(mmap_engine.Data(), mmap_engine.Size()));

    if (!engine_) {
        CUDA_GENERAL_ERROR("deserializeCudaEngine failed for " + engine_path.string());
    }

    context_.reset(engine_->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED));
    if (!context_) {
        CUDA_GENERAL_ERROR("createExecutionContext failed for " + engine_path.string());
    }

    // Pre-scan valid engine input tensor names via getIOTensorName() so we never call
    // getTensorIOMode() with absent TRT-LLM 1.2 tensor names on 0.12 engines (silences TRT Error Code 3).
    std::unordered_set<std::string> engine_input_tensors;
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* tensor_name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(tensor_name) == nvinfer1::TensorIOMode::kINPUT) {
            engine_input_tensors.emplace(tensor_name);
        }
    }

    // Query the pre-scanned set instead of calling engine_->getTensorIOMode(name) directly
    auto has_input_tensor = [&](const char* name) -> bool {
        return engine_input_tensors.find(name) != engine_input_tensors.end();
    };

    has_position_ids_ = has_input_tensor("position_ids");

    // Inspect Profile 0 max token count for automatic chunked prefill
    if (has_input_tensor("input_ids")) {
        auto in_max_dims = engine_->getProfileShape(
            "input_ids", 0, nvinfer1::OptProfileSelector::kMAX);
        if (in_max_dims.nbDims == 1 && in_max_dims.d[0] > 0) {
            max_profile0_tokens_ = static_cast<int32_t>(in_max_dims.d[0]);
        }
    }

    // Ground-truth layer count (guard against scalar shape (1) in TRT-LLM 0.12)
    int32_t attn_win_len = cfg_.num_layers;
    if (has_input_tensor("host_max_attention_window_sizes")) {
        auto attn_win_dims = engine_->getTensorShape("host_max_attention_window_sizes");
        if (attn_win_dims.nbDims == 1 && attn_win_dims.d[0] > 0) {
            attn_win_len = static_cast<int32_t>(attn_win_dims.d[0]);
            if (attn_win_len > 1) {
                cfg_.num_layers = attn_win_len;
            }
        }
    }

    // Cap (never inflate!) max_draft_len against the compiled last_token_ids profile
    if (cfg_.max_draft_len > 0 && has_input_tensor("last_token_ids")) {
        auto last_tok_max_dims = engine_->getProfileShape(
            "last_token_ids", 0, nvinfer1::OptProfileSelector::kMAX);
        if (last_tok_max_dims.nbDims == 1 && last_tok_max_dims.d[0] > 0) {
            int32_t profile_max_draft = static_cast<int32_t>(last_tok_max_dims.d[0] - 1);
            if (profile_max_draft < cfg_.max_draft_len) {
                cfg_.max_draft_len = profile_max_draft;
            }
        }
    }

    auto logits_dims = engine_->getTensorShape("logits");
    if (logits_dims.nbDims == 2 && logits_dims.d[1] > 0) {
        cfg_.vocab_size_padded = static_cast<int32_t>(logits_dims.d[1]);
    }
    cfg_.vocab_size = std::min(cfg_.vocab_size, 151665);

    h_probs_scratch_.resize(static_cast<size_t>(cfg_.vocab_size));
    h_logits_scratch_.resize(static_cast<size_t>(cfg_.max_draft_len + 1) * cfg_.vocab_size_padded);

    std::cout << "[EngineInit] Loading " << engine_path.string() << "\n"
              << "             Layers=" << cfg_.num_layers
              << " | KVHeads=" << cfg_.num_kv_heads
              << " | HeadSize=" << cfg_.head_size
              << " | TokensPerBlock=" << cfg_.tokens_per_block
              << " | MaxSeqLen=" << cfg_.max_seq_len
              << " | MaxDraftLen=" << cfg_.max_draft_len
              << " | Profile0MaxTok=" << max_profile0_tokens_
              << " | VocabPadded=" << cfg_.vocab_size_padded
              << " | PagedCtxFMHA=" << (cfg_.use_paged_context_fmha ? "ON" : "OFF") << "\n";

    // Allocate Primary Paged KV Cache Pool in VRAM
    // Each block holds: 2 (K and V) * num_layers * num_kv_heads * tokens_per_block * head_size FP16 elements
    size_t elements_per_block = static_cast<size_t>(2) * cfg_.num_layers *
                                cfg_.num_kv_heads * cfg_.tokens_per_block * cfg_.head_size;
    size_t total_kv_elements = static_cast<size_t>(max_kv_blocks_) * elements_per_block;
    CUDA_TRY(d_kv_cache_pool_.resize(total_kv_elements, stream_));

    double kv_mb = static_cast<double>(d_kv_cache_pool_.byte_size()) / (1024.0 * 1024.0);
    std::cout << "[EngineInit] Allocated " << max_kv_blocks_ << " KV Cache blocks ("
              << kv_mb << " MiB, max " << (max_kv_blocks_ * cfg_.tokens_per_block) << " tokens)\n";

    // Pre-allocate Device and Pinned Host Tensors
    int32_t max_verify_tokens = std::max(1, cfg_.max_draft_len + 1);
    CUDA_TRY(d_input_ids_.resize(std::max(2048, max_profile0_tokens_), stream_));
    CUDA_TRY(d_position_ids_.resize(std::max(2048, max_profile0_tokens_), stream_));
    CUDA_TRY(d_last_token_ids_.resize(max_verify_tokens, stream_));
    CUDA_TRY(d_sequence_length_.resize(1, stream_));
    CUDA_TRY(d_context_lengths_.resize(1, stream_));
    CUDA_TRY(d_cache_indirection_.resize_fill(cfg_.max_seq_len, 0, stream_));

    // KV Cache block offsets: supports 4D (1, B, 2, max_blocks) and 3D (B, 2, max_blocks)
    auto offset_shape = engine_->getTensorShape("kv_cache_block_offsets");
    auto offset_max_dims = engine_->getProfileShape(
        "kv_cache_block_offsets", 0, nvinfer1::OptProfileSelector::kMAX);
    int32_t offset_rank = (offset_shape.nbDims >= 3) ? offset_shape.nbDims : 4;
    int32_t max_blocks_per_seq = (offset_max_dims.nbDims >= 3 &&
                                  offset_max_dims.d[offset_max_dims.nbDims - 1] > 0)
                                     ? static_cast<int32_t>(offset_max_dims.d[offset_max_dims.nbDims - 1])
                                     : 129;
    const int32_t active_blocks = std::min(max_kv_blocks_, max_blocks_per_seq);
    CUDA_TRY(h_kv_cache_block_offsets_.resize_fill(2 * max_blocks_per_seq, 0, stream_));
    for (int32_t b = 0; b < active_blocks; ++b) {
        h_kv_cache_block_offsets_[b] = 2 * b * cfg_.num_layers;
        h_kv_cache_block_offsets_[max_blocks_per_seq + b] = 2 * b * cfg_.num_layers + 1;
    }
    CUDA_TRY(d_kv_cache_block_offsets_.resize_fill(2 * max_blocks_per_seq, 0, stream_));
    CUDA_TRY(InitKvCacheBlockOffsets(d_kv_cache_block_offsets_.data(),
                                     active_blocks,
                                     max_blocks_per_seq,
                                     cfg_.num_layers,
                                     stream_));

    // host_kv_cache_pool_pointers: supports 2D (1, 2) and 1D (2)
    nvinfer1::Dims pool_ptr_dims{2, {1, 2}};
    if (has_input_tensor("host_kv_cache_pool_pointers")) {
        auto d = engine_->getTensorShape("host_kv_cache_pool_pointers");
        if (d.nbDims == 1) {
            pool_ptr_dims = nvinfer1::Dims{1, {std::max<int64_t>(2, d.d[0])}};
        } else if (d.nbDims == 2) {
            pool_ptr_dims = nvinfer1::Dims{2, {1, std::max<int64_t>(2, d.d[1])}};
        }
    }
    int32_t pool_ptr_elems = (pool_ptr_dims.nbDims == 2) ? static_cast<int32_t>(pool_ptr_dims.d[1])
                                                         : static_cast<int32_t>(pool_ptr_dims.d[0]);
    CUDA_TRY(h_kv_cache_pool_pointers_.resize_fill(pool_ptr_elems, 0, stream_));
    h_kv_cache_pool_pointers_[0] = reinterpret_cast<int64_t>(d_kv_cache_pool_.data());

    // host_kv_cache_pool_mapping: supports 2D (num_layers, 2) in 1.2.0 and 1D (num_layers) in 0.12.0
    nvinfer1::Dims pool_map_dims{2, {cfg_.num_layers, 2}};
    if (has_input_tensor("host_kv_cache_pool_mapping")) {
        auto d = engine_->getTensorShape("host_kv_cache_pool_mapping");
        if (d.nbDims == 1) {
            int32_t map_len = (d.d[0] > 0) ? static_cast<int32_t>(d.d[0]) : cfg_.num_layers;
            CUDA_TRY(h_kv_cache_pool_mapping_.resize_fill(map_len, 0, stream_));
            pool_map_dims = nvinfer1::Dims{1, {map_len}};
        } else {
            CUDA_TRY(h_kv_cache_pool_mapping_.resize(cfg_.num_layers * 2, stream_));
            for (int32_t l = 0; l < cfg_.num_layers; ++l) {
                h_kv_cache_pool_mapping_[l * 2 + 0] = 0;
                h_kv_cache_pool_mapping_[l * 2 + 1] = l;
            }
            pool_map_dims = nvinfer1::Dims{2, {cfg_.num_layers, 2}};
        }
    }

    // host_runtime_perf_knobs: introspect exact length (varies across TRT-LLM versions)
    int32_t knobs_len = 16;
    if (has_input_tensor("host_runtime_perf_knobs")) {
        auto d = engine_->getTensorShape("host_runtime_perf_knobs");
        if (d.nbDims == 1 && d.d[0] > 0) {
            knobs_len = static_cast<int32_t>(d.d[0]);
        }
    }

    CUDA_TRY(h_request_types_.resize(1, stream_));
    CUDA_TRY(h_past_kv_lengths_.resize(1, stream_));
    CUDA_TRY(h_context_lengths_.resize(1, stream_));
    CUDA_TRY(h_max_attn_window_sizes_.resize_fill(attn_win_len, cfg_.max_seq_len, stream_));
    CUDA_TRY(h_sink_token_length_.resize_fill(1, 0, stream_));
    CUDA_TRY(h_runtime_perf_knobs_.resize_fill(knobs_len, -1, stream_));
    if (knobs_len > 1) {
        h_runtime_perf_knobs_[1] = 1; // enable_context_fmha_fp32_acc
    }
    CUDA_TRY(h_context_progress_.resize_fill(1, 0, stream_));

    // Output logits buffer: up to (max_draft_len + 1) rows of vocab_size_padded FP32 floats
    CUDA_TRY(d_logits_.resize(static_cast<size_t>(max_verify_tokens) * cfg_.vocab_size_padded, stream_));
    // Allocate ZeroCopy slot for GPU ArgMax
    CUDA_TRY(z_argmax_token_.resize(1, stream_));

    max_blocks_per_seq_ = max_blocks_per_seq;

    // Helper: bind address (and optional static shape) only if the tensor exists in this engine
    auto bind_if_present = [&](const char* name, void* ptr,
                               std::optional<nvinfer1::Dims> static_shape = std::nullopt) {
        if (!has_input_tensor(name)) return;
        context_->setTensorAddress(name, ptr);
        bound_input_count_++;
        if (static_shape.has_value()) {
            context_->setInputShape(name, *static_shape);
        }
    };

    nvinfer1::Dims kv_offset_dims = (offset_rank == 4)
                                        ? nvinfer1::Dims{4, {1, 1, 2, max_blocks_per_seq_}}
                                        : nvinfer1::Dims{3, {1, 2, max_blocks_per_seq_}};

    // Dynamic-shape inputs (address bound once; shapes updated in BindShapesAndEnqueue)
    bind_if_present("input_ids", d_input_ids_.data());
    bind_if_present("position_ids", d_position_ids_.data());
    bind_if_present("last_token_ids", d_last_token_ids_.data());

    // Static-shape inputs (address + shape bound once)
    bind_if_present("kv_cache_block_offsets", d_kv_cache_block_offsets_.data(), kv_offset_dims);
    bind_if_present("host_kv_cache_block_offsets", h_kv_cache_block_offsets_.data(), kv_offset_dims);
    bind_if_present("host_kv_cache_pool_pointers", h_kv_cache_pool_pointers_.data(), pool_ptr_dims);
    bind_if_present("host_kv_cache_pool_mapping", h_kv_cache_pool_mapping_.data(), pool_map_dims);
    bind_if_present("sequence_length", d_sequence_length_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("host_request_types", h_request_types_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("host_past_key_value_lengths", h_past_kv_lengths_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("context_lengths", d_context_lengths_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("host_runtime_perf_knobs", h_runtime_perf_knobs_.data(), nvinfer1::Dims{1, {knobs_len}});
    bind_if_present("host_context_progress", h_context_progress_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("host_context_lengths", h_context_lengths_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("host_max_attention_window_sizes", h_max_attn_window_sizes_.data(), nvinfer1::Dims{1, {attn_win_len}});
    bind_if_present("host_sink_token_length", h_sink_token_length_.data(), nvinfer1::Dims{1, {1}});
    bind_if_present("cache_indirection", d_cache_indirection_.data(), nvinfer1::Dims{3, {1, 1, cfg_.max_seq_len}});

    context_->setTensorAddress("logits", d_logits_.data());

    // Diagnostic check: warn immediately if TRT-LLM 0.12 requires any unexpected input tensor
    for (int32_t i = 0; i < engine_->getNbIOTensors(); ++i) {
        const char* name = engine_->getIOTensorName(i);
        if (engine_->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT &&
            context_->getTensorAddress(name) == nullptr) {
            unbound_input_names_.emplace_back(name);
            std::cerr << "[EngineInit][WARN] Unbound input tensor in engine: " << name << "\n";
        }
    }

    last_num_tokens_ = -1;
    last_num_logits_ = -1;

    // Ensure all async initialization fills/copies on stream_ finish before first enqueue
    CUDA_TRY(cudaStreamSynchronize(stream_));

    return CudaError();
}

CudaError SingleEngineSession::BindSharedWorkspace(void* workspace_ptr) {
    if (!context_) {
        CUDA_GENERAL_ERROR("Execution context not initialized");
    }
    context_->setDeviceMemoryV2(workspace_ptr, static_cast<int64_t>(GetContextMemorySize()));
    return CudaError();
}

CudaError SingleEngineSession::Reset() {
    prompt_len_ = 0;
    CUDA_TRY(d_cache_indirection_.fill(0, stream_));
    return CudaError();
}

CudaError SingleEngineSession::BindShapesAndEnqueue(int32_t num_tokens,
                                                    int32_t num_logits_to_gather) {
    // Only update dynamic input shapes when they actually change from the previous call!
    if (num_tokens != last_num_tokens_) {
        context_->setInputShape("input_ids", nvinfer1::Dims{1, {num_tokens}});
        if (has_position_ids_) {
            context_->setInputShape("position_ids", nvinfer1::Dims{1, {num_tokens}});
        }
        last_num_tokens_ = num_tokens;
    }
    if (num_logits_to_gather != last_num_logits_) {
        context_->setInputShape("last_token_ids", nvinfer1::Dims{1, {num_logits_to_gather}});
        last_num_logits_ = num_logits_to_gather;
    }

    if (!context_->enqueueV3(stream_)) {
        CUDA_GENERAL_ERROR("TensorRT enqueueV3 failed during forward pass");
    }
    return CudaError();
}

CudaError SingleEngineSession::EnqueueArgMaxAndPrepareNextDraft(int32_t logit_row,
                                                                int32_t* d_out_token,
                                                                int32_t next_past_kv_len) {
    const float* row_ptr = d_logits_.data() +
                           static_cast<size_t>(logit_row) * cfg_.vocab_size_padded;
    CUDA_TRY(ArgMaxAndPrepareDraft(row_ptr,
                                   cfg_.vocab_size,
                                   d_out_token,
                                   next_past_kv_len,
                                   next_past_kv_len + 1,
                                   prompt_len_,
                                   d_input_ids_.data(),
                                   d_position_ids_.data(),
                                   d_last_token_ids_.data(),
                                   d_sequence_length_.data(),
                                   d_context_lengths_.data(),
                                   stream_));
    return CudaError();
}

CudaError SingleEngineSession::ForwardPreparedDraftStep(int32_t past_kv_len) {
    h_request_types_[0]   = 1;
    h_past_kv_lengths_[0] = past_kv_len;
    h_context_lengths_[0] = prompt_len_;
    return BindShapesAndEnqueue(1, 1);
}

CudaError SingleEngineSession::Forward(const std::vector<int32_t>& tokens,
                                       int32_t past_kv_len,
                                       bool is_context,
                                       int32_t num_logits_to_gather,
                                       bool use_gpu_prep) {
    const int32_t num_tokens = static_cast<int32_t>(tokens.size());
    // Check against cfg_.max_draft_len and d_logits_.size() instead of d_last_token_ids_.size(),
    // because Block::assign() shrinks d_last_token_ids_.size() to 1 during prefill while keeping full capacity.
    const int32_t max_verify_tokens = std::max(1, cfg_.max_draft_len + 1);
    const size_t required_logits = static_cast<size_t>(num_logits_to_gather) * cfg_.vocab_size_padded;
    if (num_logits_to_gather <= 0 ||
        num_logits_to_gather > max_verify_tokens ||
        required_logits > d_logits_.size()) {
        CUDA_GENERAL_ERROR("Requested num_logits_to_gather=" + std::to_string(num_logits_to_gather) +
                           " exceeds engine's allocated capacity (" +
                           std::to_string(max_verify_tokens) + ")");
    }
    if (num_tokens > max_profile0_tokens_ && num_logits_to_gather == 1) {
        int32_t offset = 0;
        while (offset < num_tokens) {
            int32_t chunk_len = std::min(max_profile0_tokens_, num_tokens - offset);
            std::vector<int32_t> chunk(tokens.begin() + offset,
                                       tokens.begin() + offset + chunk_len);
            // Every chunk runs with req_type = 0 (Chunked Context); the final chunk's
            // output logit at row 0 is preserved in d_logits_ for sampling.
            CUDA_TRY(Forward(chunk, past_kv_len + offset, /*is_context=*/true,
                             /*num_logits_to_gather=*/1, use_gpu_prep));
            offset += chunk_len;
        }
        return CudaError();
    }

    const int32_t total_seq_len = past_kv_len + num_tokens;

    // Update sequence lengths and request types
    int32_t req_type = (is_context || num_tokens > 1) ? 0 : 1;
    int32_t ctx_len  = (req_type == 0) ? num_tokens : prompt_len_;

    h_request_types_[0]   = req_type;
    h_past_kv_lengths_[0] = past_kv_len;
    h_context_lengths_[0] = ctx_len;

    if (use_gpu_prep && num_tokens <= kMaxSpeculativeDraftLen + 1) {
        ForwardInputPack pack{};
        for (int32_t i = 0; i < num_tokens; ++i) {
            pack.tokens[i] = tokens[i];
        }
        pack.num_tokens = num_tokens;
        pack.past_kv_len = past_kv_len;
        pack.num_logits_to_gather = num_logits_to_gather;
        pack.total_seq_len = total_seq_len;
        pack.ctx_len = ctx_len;

        CUDA_TRY(PrepareForwardTensors(pack,
                                       d_input_ids_.data(),
                                       d_position_ids_.data(),
                                       d_last_token_ids_.data(),
                                       d_sequence_length_.data(),
                                       d_context_lengths_.data(),
                                       stream_));
    } else {
        // Populate input_ids and position_ids [past_kv_len .. past_kv_len + num_tokens - 1]
        std::vector<int32_t> pos_ids(num_tokens);
        for (int32_t i = 0; i < num_tokens; ++i) {
            pos_ids[i] = past_kv_len + i;
        }

        // Populate last_token_ids (1-based indices into input_ids for logit gathering)
        std::vector<int32_t> last_ids(num_logits_to_gather);
        if (num_logits_to_gather == 1) {
            last_ids[0] = num_tokens; // Gather only the final token's logits
        } else {
            int32_t start_token_idx = num_tokens - num_logits_to_gather;
            for (int32_t i = 0; i < num_logits_to_gather; ++i) {
                last_ids[i] = start_token_idx + i + 1;
            }
        }
        CUDA_TRY(d_input_ids_.assign(tokens, stream_));
        CUDA_TRY(d_position_ids_.assign(pos_ids, stream_));
        CUDA_TRY(d_last_token_ids_.assign(last_ids, stream_));

        std::vector<int32_t> dev_seq_len = {total_seq_len};
        std::vector<int32_t> dev_ctx_len = {ctx_len};
        CUDA_TRY(d_sequence_length_.assign(dev_seq_len, stream_));
        CUDA_TRY(d_context_lengths_.assign(dev_ctx_len, stream_));
    }

    return BindShapesAndEnqueue(num_tokens, num_logits_to_gather);
}

CudaError SingleEngineSession::ForwardFromDeviceToken(const int32_t* d_token_ptr,
                                                      int32_t past_kv_len) {
    const int32_t num_tokens = 1;
    const int32_t total_seq_len = past_kv_len + 1;

    h_request_types_[0]   = 1;
    h_past_kv_lengths_[0] = past_kv_len;
    h_context_lengths_[0] = prompt_len_;

    CUDA_TRY(PrepareDraftForwardFromDevice(d_token_ptr,
                                           past_kv_len,
                                           total_seq_len,
                                           prompt_len_,
                                           d_input_ids_.data(),
                                           d_position_ids_.data(),
                                           d_last_token_ids_.data(),
                                           d_sequence_length_.data(),
                                           d_context_lengths_.data(),
                                           stream_));

    return BindShapesAndEnqueue(num_tokens, 1);
}

CudaError SingleEngineSession::ForwardTargetVerificationFromDevice(int32_t bonus_token,
                                                                   const int32_t* d_draft_proposals,
                                                                   int32_t cur_k,
                                                                   int32_t past_kv_len) {
    // Check against cfg_.max_draft_len and d_logits_.size() instead of d_last_token_ids_.size()
    // (d_last_token_ids_.size() shrinks to 1 after prefill assign, while capacity remains max_draft_len + 1).
    const size_t required_logits = static_cast<size_t>(cur_k + 1) * cfg_.vocab_size_padded;
    if (cur_k <= 0 ||
        cur_k > cfg_.max_draft_len ||
        required_logits > d_logits_.size()) {
        CUDA_GENERAL_ERROR("Target verification cur_k=" + std::to_string(cur_k) +
                           " exceeds engine's allocated MaxDraftLen (" +
                           std::to_string(cfg_.max_draft_len) + ")");
    }
    const int32_t num_tokens = cur_k + 1;
    const int32_t total_seq_len = past_kv_len + num_tokens;

    h_request_types_[0]   = 0;
    h_past_kv_lengths_[0] = past_kv_len;
    h_context_lengths_[0] = num_tokens;

    CUDA_TRY(PrepareTargetVerificationFromDevice(bonus_token,
                                                 d_draft_proposals,
                                                 cur_k,
                                                 past_kv_len,
                                                 total_seq_len,
                                                 num_tokens,
                                                 d_input_ids_.data(),
                                                 d_position_ids_.data(),
                                                 d_last_token_ids_.data(),
                                                 d_sequence_length_.data(),
                                                 d_context_lengths_.data(),
                                                 stream_));

    return BindShapesAndEnqueue(num_tokens, num_tokens);
}

CudaError SingleEngineSession::EnqueueArgMaxToDevice(int32_t logit_row,
                                                     int32_t* d_out_token) {
    // ArgMax over [0 .. vocab_size - 1] writing only 4 bytes to ZeroCopy memory
    const float* row_ptr = d_logits_.data() +
                           static_cast<size_t>(logit_row) * cfg_.vocab_size_padded;
    CUDA_TRY(ArgMaxSingleRow(row_ptr, cfg_.vocab_size, d_out_token, stream_));
    return CudaError();
}

CudaError SingleEngineSession::EnqueueSampleToDevice(int32_t logit_row,
                                                     int32_t* d_out_token,
                                                     const SamplingParams& sampling,
                                                     uint64_t step_counter,
                                                     float* out_probs) {
    if (logit_row < 0 || logit_row > cfg_.max_draft_len || cfg_.vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid logit_row or vocab_size in EnqueueSampleToDevice");
    }
    const float* row_ptr = d_logits_.data() +
                           static_cast<size_t>(logit_row) * cfg_.vocab_size_padded;
    CUDA_TRY(SampleTokenWithParams(row_ptr,
                                   cfg_.vocab_size,
                                   sampling,
                                   step_counter,
                                   logit_row,
                                   d_out_token,
                                   out_probs,
                                   stream_));

    return CudaError();
}

cuda::CudaError SingleEngineSession::SampleTokenCpu(int32_t logit_row,
                                                    int32_t& out_token,
                                                    const SamplingParams& sampling,
                                                    uint64_t step_counter) {
    CUDA_TRY(d_logits_.to_vector(h_logits_scratch_, stream_));

    const size_t row_offset = static_cast<size_t>(logit_row) * cfg_.vocab_size_padded;
    const size_t vocab_n = static_cast<size_t>(cfg_.vocab_size);
    if (row_offset + vocab_n > h_logits_scratch_.size()) {
        CUDA_GENERAL_ERROR("logit_row or vocab_size out of bounds in SampleToken");
    }
    if (h_probs_scratch_.size() < vocab_n) {
        h_probs_scratch_.resize(vocab_n);
    }

    const float inv_temp = 1.0f / sampling.temperature;
    const float* row = h_logits_scratch_.data() + row_offset;

    // 1. Sanitize logits & locate deterministic argmax (lowest index on tie)
    float max_scaled = -FLT_MAX;
    int32_t argmax_idx = 0;
    for (size_t i = 0; i < vocab_n; ++i) {
        const float v = std::isfinite(row[i]) ? row[i] : -FLT_MAX;
        const float scaled = v * inv_temp;
        if (scaled > max_scaled || (scaled == max_scaled && static_cast<int32_t>(i) < argmax_idx)) {
            max_scaled = scaled;
            argmax_idx = static_cast<int32_t>(i);
        }
    }

    // 2. Optional top_k mask (applied before softmax/top_p, matching Phase 2 GPU order)
    std::vector<uint8_t> keep_mask(vocab_n, 1U);
    if (sampling.top_k > 0 && static_cast<size_t>(sampling.top_k) < vocab_n) {
        const size_t k = static_cast<size_t>(sampling.top_k);
        std::vector<int32_t> indices(vocab_n);
        std::iota(indices.begin(), indices.end(), 0);

        std::nth_element(
            indices.begin(),
            indices.begin() + static_cast<std::ptrdiff_t>(k),
            indices.end(),
            [&](int32_t a, int32_t b) {
                const float sa = std::isfinite(row[a]) ? (row[a] * inv_temp) : -FLT_MAX;
                const float sb = std::isfinite(row[b]) ? (row[b] * inv_temp) : -FLT_MAX;
                if (sa != sb) return sa > sb;
                return a < b;
            });

        std::fill(keep_mask.begin(), keep_mask.end(), 0U);
        for (size_t i = 0; i < k; ++i) {
            keep_mask[static_cast<size_t>(indices[i])] = 1U;
        }
    }

    // 3. Softmax over top_k-filtered logits
    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_n; ++i) {
        if (!keep_mask[i]) {
            h_probs_scratch_[i] = 0.0;
            continue;
        }
        const float v = std::isfinite(row[i]) ? row[i] : -FLT_MAX;
        const float scaled = v * inv_temp;
        const double e = std::isfinite(max_scaled)
                             ? std::exp(static_cast<double>(scaled - max_scaled))
                             : 0.0;
        h_probs_scratch_[i] = e;
        sum_exp += e;
    }

    if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
        out_token = argmax_idx;
        return CudaError();
    }

    for (size_t i = 0; i < vocab_n; ++i) {
        h_probs_scratch_[i] /= sum_exp;
    }

    // 4. Optional top_p (nucleus) truncation (always retaining argmax_idx)
    const float top_p = (sampling.top_p <= 0.0f || sampling.top_p > 1.0f) ? 1.0f : sampling.top_p;
    if (top_p < 1.0f) {
        std::vector<int32_t> order(vocab_n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            const double pa = h_probs_scratch_[static_cast<size_t>(a)];
            const double pb = h_probs_scratch_[static_cast<size_t>(b)];
            if (pa != pb) return pa > pb;
            return a < b;
        });

        double cum_prob = 0.0;
        size_t cutoff_pos = 0;
        for (; cutoff_pos < order.size(); ++cutoff_pos) {
            const size_t idx = static_cast<size_t>(order[cutoff_pos]);
            cum_prob += h_probs_scratch_[idx];
            if (cum_prob >= static_cast<double>(top_p)) {
                ++cutoff_pos;
                break;
            }
        }

        std::vector<uint8_t> nucleus_keep(vocab_n, 0U);
        for (size_t i = 0; i < cutoff_pos; ++i) {
            nucleus_keep[static_cast<size_t>(order[i])] = 1U;
        }
        nucleus_keep[static_cast<size_t>(argmax_idx)] = 1U;

        double renorm_sum = 0.0;
        for (size_t i = 0; i < vocab_n; ++i) {
            if (!nucleus_keep[i]) {
                h_probs_scratch_[i] = 0.0;
            }
            renorm_sum += h_probs_scratch_[i];
        }

        if (renorm_sum > 0.0 && std::isfinite(renorm_sum)) {
            for (size_t i = 0; i < vocab_n; ++i) {
                h_probs_scratch_[i] /= renorm_sum;
            }
        } else {
            std::fill(h_probs_scratch_.begin(), h_probs_scratch_.end(), 0.0);
            h_probs_scratch_[static_cast<size_t>(argmax_idx)] = 1.0;
        }
    }

    // 5. Shared Philox4x32-10 inverse-CDF draw
    Philox4x32State rng = Philox4x32::MakeState(
        sampling.seed, step_counter, logit_row, /*sub_idx=*/0U);
    const double u = static_cast<double>(Philox4x32::Uniform01(rng));

    double cdf = 0.0;
    int32_t chosen = argmax_idx;
    for (size_t i = 0; i < vocab_n; ++i) {
        cdf += h_probs_scratch_[i];
        if (u <= cdf) {
            chosen = static_cast<int32_t>(i);
            break;
        }
    }
    out_token = chosen;
    return CudaError();
}

CudaError SingleEngineSession::SampleToken(int32_t logit_row,
                                           int32_t& out_token,
                                           bool use_gpu,
                                           const SamplingParams& sampling,
                                           uint64_t step_counter) {
    if (sampling.temperature <= 0.0f) {
        CUDA_GENERAL_ERROR("SampleToken requires temperature > 0.0f");
    }
    if (logit_row < 0 || logit_row > cfg_.max_draft_len || cfg_.vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid logit_row or vocab_size in SampleToken");
    }
    if (use_gpu) {
        CUDA_TRY(EnqueueSampleToDevice(logit_row, z_argmax_token_.data(),
                                       sampling, step_counter, nullptr));
        CUDA_TRY(cudaStreamSynchronize(stream_));
        out_token = z_argmax_token_[0];
        return CudaError();
    }
    return SampleTokenCpu(logit_row, out_token, sampling, step_counter);
}

CudaError SingleEngineSession::GetToken(int32_t logit_row,
                                        int32_t& out_token,
                                        bool use_gpu,
                                        const SamplingParams& sampling,
                                        uint64_t step_counter) {
    if (logit_row < 0 || logit_row > cfg_.max_draft_len || cfg_.vocab_size <= 0) {
        CUDA_GENERAL_ERROR("Invalid logit_row or vocab_size in GetToken");
    }

    if (sampling.IsGreedy()) {
        if (use_gpu) {
            CUDA_TRY(EnqueueSampleToDevice(logit_row, z_argmax_token_.data(),
                                           sampling, step_counter, nullptr));
            CUDA_TRY(cudaStreamSynchronize(stream_));
            out_token = z_argmax_token_[0];
            return CudaError();
        }

        std::vector<float> host_logits;
        CUDA_TRY(d_logits_.to_vector(host_logits, stream_));

        const size_t row_offset = static_cast<size_t>(logit_row) * cfg_.vocab_size_padded;
        if (row_offset + cfg_.vocab_size > host_logits.size()) {
            CUDA_GENERAL_ERROR("logit_row out of bounds in GetToken");
        }
        auto row_begin = host_logits.begin() + static_cast<std::ptrdiff_t>(row_offset);
        auto row_end   = row_begin + cfg_.vocab_size;
        auto max_it    = std::max_element(row_begin, row_end);
        out_token = static_cast<int32_t>(std::distance(row_begin, max_it));
        return CudaError();
    }

    return SampleToken(logit_row, out_token, use_gpu, sampling, step_counter);
}

} // namespace mespdec
