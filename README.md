# Multi-Engine Speculative Decoding (C++17 / CUDA / TensorRT-LLM)

![Platform](https://img.shields.io/badge/Platform-Linux_x64_%7C_Jetson_Orin-blue)
![Language](https://img.shields.io/badge/Language-C%2B%2B17_%7C_CUDA-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

**Author:** Igor Khozhanov  
**Contact:** [khozhanov@gmail.com](mailto:khozhanov@gmail.com) | [LinkedIn](https://www.linkedin.com/in/igor-khozhanov-76964412b/) | Telegram: [@igkho_tg](https://t.me/igkho_tg)  
**Status:** Open to Senior C++/CUDA, AI Inference & HPC roles and remote B2B contracts (EU/Global invoicing ready)

---

A bare-metal **C++17 / CUDA** speculative decoding runtime that orchestrates two independent **TensorRT-LLM** engines (`Draft` + `Target`) alongside a zero-allocation **CPU Prompt-Lookup (N-Gram) Pre-Drafter** and custom **CUDA verification kernels**. Built directly on top of TensorRT's `nvinfer1::IExecutionContext::enqueueV3` API without Python runtime overhead or black-box serving wrappers.

Designed and validated across both discrete PCIe GPUs (**RTX 3060 Ti 8 GB, x86_64, TRT-LLM 1.2.0**) and Unified Memory edge silicon (**NVIDIA Jetson Orin Nano Super 8 GB UMA, aarch64, TRT-LLM 0.12.0**), achieving **2.07x end-to-end speedup (50 tok/s)** on Jetson and **1.99x (205 tok/s)** on desktop with **bit-exact greedy output** matching Target-only autoregressive decoding.

> Built with the same zero-allocation RAII CUDA primitives (`Block<T>`, `HostStagingBlock<T>`, `CudaStream`, `CudaEvent`, `CudaError`) pioneered in [ZeroHostCopyInference](https://github.com/igkho/ZeroHostCopyInference).

---

## Execution Flow (Single-Sync GPU Speculative Step)

```mermaid
flowchart TD
    A["Verified History + Bonus Token (CPU)"] --> B{"CPU N-Gram Lookup<br/>L1 Cache (~0.3–3 µs)"}
    B -- "Hit (cur_k tokens)" --> E
    B -- "Miss" --> C["Draft Step 0: Fused M-Token KV Catch-up<br/>0.5B Engine (req_type = 0)"]
    C --> D["Draft Steps 1..K-1: Fused ArgMaxAndPrepareDraftKernel<br/>0.5B Engine (Zero Host Sync)"]
    D --> E["Target Verification: K+1 Tokens in 1 Pass<br/>3B / 7B Engine (req_type = 0, FP32 FMHA Acc)"]
    E --> F["VerifySpeculativeStep<br/>Parallel float4 ArgMax + __ballot_sync / __ffs"]
    F --> G["Single cudaStreamSynchronize()<br/>Read SpeculativeVerifyResult from ZeroCopy RAM"]
    G --> H["Emit 1..K+1 Verified Tokens & Reconcile KV Cursors"]
    H --> A
```

## Key Architectural Highlights

* **Direct TensorRT `enqueueV3` Control & Cross-Version Introspection:** Dynamically scans engine I/O tensors via `getIOTensorName()` and `getTensorShape()`, adapting seamlessly across TensorRT-LLM `0.12.0` (15 inputs, Jetson JetPack 6.2) and `1.2.0` (17 inputs, x86_64) without hardcoded version assumptions.
* **Single-Sync GPU Speculative Pipeline (`-g`):**
  * **Constant-Memory Input Prep:** `PrepareForwardTensorsKernel` populates all 5 device metadata tensors (`input_ids`, `position_ids`, `last_token_ids`, `sequence_length`, `context_lengths`) in one launch.
  * **Fused Draft Chaining:** `ArgMaxAndPrepareDraftKernel` fuses 128-bit `float4`-vectorized vocabulary ArgMax (with deterministic lowest-index tie-breaking matching `std::max_element` and active-vocabulary masking `151,665` vs. `151,936`/`152,064`) with next-step Draft input preparation—eliminating inter-step host syncs and saving a kernel launch per draft token.
  * **Warp-Ballot Verification:** `VerifySpeculativeStep` runs parallel multi-row ArgMax across `K + 1` Target logit rows and resolves the exact acceptance length in a single warp via `__ballot_sync` + `__ffs`, writing a compact `SpeculativeVerifyResult` struct directly into `ZeroCopy` mapped memory.
  * **Result:** Exactly **1 `cudaStreamSynchronize`** per speculative step, with verification + ArgMax accounting for **0.07%–0.11%** of runtime.
* **CPU N-Gram Pre-Drafter + Generalized M-Token Draft KV Catch-up (`--ngram`):** Searches verified token history in L1 cache (`~0.3–3 µs/step`) for matching trailing 3–4-gram suffixes. On a hit, the neural Draft engine is bypassed completely; on the next neural step, `ConsumeDraftCatchupSlice()` reconciles the Draft KV cursor in a single fused chunked-context forward pass.
* **8 GB Unified Memory (UMA) Engineering:**
  * **Zero-Heap-Copy Engine Loading (`MmapFileReader`):** Uses `mmap(PROT_READ, MAP_PRIVATE)` with `MADV_SEQUENTIAL` and `MADV_DONTNEED` so deserializing multi-gigabyte `rank0.engine` files never allocates a duplicate host `std::vector<char>` buffer in shared physical RAM.
  * **Shared Execution Scratchpad:** Both Draft and Target `IExecutionContext` instances use `ExecutionContextAllocationStrategy::kUSER_MANAGED` and share a single device workspace via `setDeviceMemoryV2()`.
  * **Hardware-Aware Memory Locality (`Block.h`):** `HostStagingBlock<T>` compiles to `cudaMallocHost` (`Pinned`) on x86_64 PCIe and `cudaHostAllocMapped` (`ZeroCopy`) on Jetson `aarch64`, with pure-GPU Paged KV Cache offset initialization (`InitKvCacheBlockOffsetsKernel`) and a single source-of-truth non-blocking `CudaStream`.
* **Zero-Dependency Qwen2.5 Byte-Level BPE Tokenizer:** Pure C++17 encoder/detokenizer parsing HuggingFace `vocab.json` and `merges.txt` with Qwen2.5 ChatML templating and `\p{N}` single-digit splitting.

---

## Verified Benchmarks

Benchmark prompt: 167-token C++17 code-editing prompt (`Add a cudaEventRecord helper method and comments to this existing C++17 class without changing the existing methods: ...`), greedy decoding (`--max-len 1024 --stop-on-eos -k 6 -g --ngram`). In all runs, Speculative output is **100% bit-identical** to Target-Only output.

### 1. NVIDIA Jetson Orin Nano Super 8 GB (25W, `sm_87`, JetPack 6.2 / TRT-LLM `0.12.0`)

| Mode | Engines | Overall Throughput | Decode Throughput | Avg Latency | Speedup vs. Target |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Draft-Only** | `Qwen2.5-Coder-0.5B` (INT8-WO) | `101 tok/s` | `105 tok/s` | `9.93 ms/tok` | — |
| **Target-Only** | `Qwen2.5-Coder-3B` (INT8-WO) | `24.1 tok/s` | `24.3 tok/s` | `41.44 ms/tok` | `1.00x` |
| **Speculative (`K=6`)** | `0.5B` + `3B` + CPU N-Gram | **`50 tok/s`** | **`51 tok/s`** | **`20.00 ms/tok`** | **`2.07x`** |

**Jetson Stage & Acceptance Telemetry (`431` tokens in `95` steps):**
* **Bandwidth-Bound Proof:** Target-Only decode takes `41.07 ms/step` for 1 token, whereas Speculative Target verification evaluates **7 tokens (`K+1`) in `43.51 ms/step`** (+5.9% latency for 7x tokens).
* **Draft Acceptance Rate:** `336 / 570` (**58.95%**), with **41.05%** of steps accepting all `6/6` draft tokens.
* **N-Gram Pre-Drafter:** Bypassed the neural Draft GPU on **19 / 95 steps (20.0%)** with **60.53%** acceptance (`69 / 114`) at **`292.16 µs` total CPU lookup time**.
* **Custom CUDA Kernel Overhead:** `6.16 ms` total across 95 steps (**0.07%** of active GPU time).

### 2. Desktop RTX 3060 Ti 8 GB (`sm_86`, x86_64 / TRT-LLM `1.2.0`)

| Mode | Engines | Overall Throughput | Decode Throughput | Avg Latency | Speedup vs. Target |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Draft-Only** | `Qwen2.5-Coder-0.5B` (INT8-WO) | `431 tok/s` | `476 tok/s` | `2.32 ms/tok` | — |
| **Target-Only** | `Qwen2.5-Coder-7B` (INT4-GPTQ) | `103 tok/s` | `106 tok/s` | `9.70 ms/tok` | `1.00x` |
| **Speculative (`K=6`)** | `0.5B` + `7B` + CPU N-Gram | **`205 tok/s`** | **`217 tok/s`** | **`4.88 ms/tok`** | **`1.99x`** |

**Desktop Stage & Acceptance Telemetry (`348` tokens in `77` steps, `4.52 tok/step`):**
* **Bandwidth-Bound Proof:** Target-Only decode takes `9.40 ms/step` for 1 token (`3,260.11 ms / 347` decode steps), whereas Speculative Target verification evaluates **7 tokens (`K+1`) in `11.34 ms/step`** (+20.7% latency for 7x tokens).
* **Draft Acceptance Rate:** `271 / 462` (**58.66%**), with **41.56%** of steps (`32 / 77`) accepting all `6/6` draft tokens.
* **N-Gram Pre-Drafter:** Bypassed the neural Draft GPU on **19 / 77 steps (24.68%)** with **55.26%** acceptance (`63 / 114`) at **`29.16 µs` total CPU lookup time**.
* **Custom CUDA Kernel Overhead:** `1.78 ms` total across 77 steps (**0.11%** of active GPU time).

### Engineering Note: 7B Compilation Ceiling on Jetson Orin Nano 8 GB UMA

On Jetson Orin Nano (`7.44 GiB` shared physical RAM), `Qwen2.5-Coder-7B-INT4-GPTQ` cannot be compiled locally via `trtllm-build`:
* TensorRT's builder kernel library + CUDA context pins `~2.62 GiB` before graph compilation.
* Qwen2.5-7B uses untied 152,064-token FP16 `vocab_embedding` and `lm_head` matrices (`~2.03 GiB`) plus `~3.3 GiB` of 4-bit transformer weights (`~5.3 GiB` total).
* Because GPU allocations (`NvMap`/`cudaMalloc`) are **unswappable** on Tegra UMA, `2.62 + 5.3+ GiB > 7.44 GiB` triggers an OOM kill regardless of NVMe swap size, making `0.5B + 3B` the optimal local compilation and speculative execution pair on 8 GB Orin Nano (while 7B compiles cleanly on 16 GB+ Orin NX / AGX Orin or discrete 8 GB VRAM + 32 GB host RAM PCs).

---

## Repository Structure

```text
MultiEngineSpeculativeDecoding/
├── CMakeLists.txt
├── LICENSE
├── scripts/
│   ├── convert_qwen_checkpoint.py  # Portable TRT-LLM Qwen converter (handles 0.12 tied-weight safetensors fix)
│   └── prepare_engines.sh          # One-command HF download + convert + trtllm-build for PC and Jetson
├── include/
│   ├── Block.h                     # Hardware-aware RAII CUDA containers (Device / Pinned / ZeroCopy)
│   ├── helpers.h                   # CudaError stack traces, CudaStream, CudaEvent, KernelGrid
│   ├── NGramPreDrafter.h           # Zero-allocation CPU N-Gram pre-drafter & Draft KV cursor manager
│   ├── PerformanceTimer.h          # CPU Stopwatch, async CUDA Event GpuTimer & telemetry reporter
│   ├── SingleEngineSession.h       # Single TRT-LLM engine session, Paged KV Cache & dynamic tensor bindings
│   ├── SpeculativeEngine.h         # Multi-engine Draft / Target / Speculative coordinator
│   ├── Tokenizer.h                 # Pure C++17 Qwen2.5 Byte-Level BPE tokenizer & ChatML encoder
│   └── VerificationKernels.h       # CUDA kernel launchers for prep, fused ArgMax, warp-ballot verify & KV init
├── src/                            # Matching .cpp and .cu implementations + CLI entry point (main.cpp)
└── tests/                          # 49 GoogleTest unit & hardware integration tests across 11 suites
```

---

## Docker Environment (Recommended)

Using pre-built TensorRT-LLM containers guarantees exact ABI alignment between `NvInfer.h`, `libnvinfer.so.10`, and `libnvinfer_plugin_tensorrt_llm.so` without manual CUDA/TensorRT setup.

### Desktop x86_64 (`TRT-LLM 1.2.0`, NVIDIA Driver `>= 590.44`)

```bash
# Pull the official NVIDIA NGC TensorRT-LLM 1.2.0 container
docker pull nvcr.io/nvidia/tensorrt-llm/release:1.2.0

# Launch container (mount your workspace containing this repo and a models/ directory)
docker run --rm -it --gpus all \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v ~/Projects/Qwen-Speculative:/workspace/data \
  -w /workspace/data \
  nvcr.io/nvidia/tensorrt-llm/release:1.2.0
```

### NVIDIA Jetson Orin Nano Super 8 GB (`JetPack 6.1/6.2`, `L4T r36.4`, `TRT-LLM 0.12.0`)

```bash
# Pull the Jetson ARM64 TensorRT-LLM 0.12.0 container
docker pull dustynv/tensorrt_llm:0.12-r36.4.0

# Launch container with NVMe-backed HF cache and temp directory
docker run --rm -it --runtime=nvidia \
  --network=host --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e HF_HOME=/workspace/data/hf_cache \
  -e TMPDIR=/workspace/data/tmp \
  -v /mnt/data/Qwen-Speculative:/workspace/data \
  -w /workspace/data \
  dustynv/tensorrt_llm:0.12-r36.4.0
```

---

## Building the Project

### Prerequisites
* CMake `>= 3.19`, C++17 compiler, CUDA Toolkit `12.x`
* TensorRT `10.x` (`NvInfer.h`, `libnvinfer.so.10`, `libnvinfer_plugin.so.10`) - bundled inside official TensorRT-LLM containers
* TensorRT-LLM runtime plugin library (`libnvinfer_plugin_tensorrt_llm.so`, auto-discovered across Python `3.12`, Python `3.10`, and `/opt/tensorrt_llm/lib`)
* Dependencies fetched automatically via CMake `FetchContent`: `CLI11`, `nlohmann/json`, `GoogleTest`

### Compile (x86_64 or Jetson `aarch64`)

`CMakeLists.txt` auto-detects `aarch64` (`PLATFORM_JETSON`, `sm_87`) vs. `x86_64` (`PLATFORM_PC`, `sm_86`):

```bash
git clone https://github.com/Igkho/MultiEngineSpeculativeDecoding.git
cd MultiEngineSpeculativeDecoding
mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release ..
make -j$(nproc)
```

*(Override desktop GPU architecture with `-DCMAKE_CUDA_ARCHITECTURES=89` etc. if needed.)*

### Run the Unit & Integration Test Suite (49 Tests)

```bash
./MultiEngineSpeculativeDecodingTests
# Optional explicit paths:
./MultiEngineSpeculativeDecodingTests \
  -e /workspace/data/models/engines/qwen2.5-coder-7b-int4-gptq/rank0.engine \
  -d /workspace/data/models/engines/qwen2.5-coder-0.5b-int8-wo/rank0.engine \
  -t /workspace/data/models/hf/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4
```

---

## Downloading & Compiling TensorRT-LLM Engines

Target engines **must** be compiled with `--speculative_decoding_mode draft_tokens_external --max_draft_len 8 --gather_generation_logits` so multi-token verification (`K + 1` logit rows) is enabled.

### Jetson Host Prep (Required on 8 GB UMA)

Run on the Jetson host (outside Docker) to disable the desktop GUI, move swap off compressed ZRAM onto a 16 GB NVMe swapfile, and lock 25W clocks:

```bash
sudo systemctl isolate multi-user.target
sudo swapoff /dev/zram* 2>/dev/null || true
sudo fallocate -l 16G /mnt/data/swapfile && sudo chmod 600 /mnt/data/swapfile
sudo mkswap /mnt/data/swapfile && sudo swapon /mnt/data/swapfile
sudo nvpmodel -m 1 && sudo jetson_clocks
sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches'
```


### Quick Start (Automated Script)

Run inside your TensorRT-LLM container (`nvcr.io/nvidia/tensorrt-llm/release:1.2.0` on x86_64 or `dustynv/tensorrt_llm:0.12-r36.4.0` on Jetson):

```bash
# Desktop x86_64 (RTX 3060 Ti 8 GB): Download, convert & build 0.5B Draft + 7B INT4-GPTQ Target
./scripts/prepare_engines.sh --platform pc --target 7b

# Desktop x86_64: Alternatively build 0.5B Draft + 3B INT8-WO Target (or --target all for both)
./scripts/prepare_engines.sh --platform pc --target 3b

# Jetson Orin Nano Super 8 GB: Download, convert & build 0.5B Draft + 3B INT8-WO Target
./scripts/prepare_engines.sh --platform jetson --target 3b
```

<details>
<summary><strong>Manual Step-by-Step Commands: Desktop x86_64 (TRT-LLM 1.2.0 — 0.5B Draft + 7B GPTQ / 3B INT8-WO Target)</strong></summary>

#### 1. Download HuggingFace Checkpoints

```bash
# Draft (0.5B)
huggingface-cli download Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --local-dir /workspace/data/models/hf/Qwen2.5-Coder-0.5B-Instruct

# Target Option A: 7B INT4-GPTQ (Recommended for 8 GB desktop VRAM)
huggingface-cli download Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4 \
  --local-dir /workspace/data/models/hf/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4

# Target Option B: 3B Instruct (INT8-WO)
huggingface-cli download Qwen/Qwen2.5-Coder-3B-Instruct \
  --local-dir /workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct
```

#### 2. Convert & Build Draft Engine (`Qwen2.5-Coder-0.5B`, INT8 Weight-Only)

```bash
python3 scripts/convert_qwen_checkpoint.py \
  --model_dir /workspace/data/models/hf/Qwen2.5-Coder-0.5B-Instruct \
  --output_dir /workspace/data/models/ckpt/qwen2.5-coder-0.5b-int8-wo \
  --dtype float16 --use_weight_only --weight_only_precision int8

trtllm-build \
  --checkpoint_dir /workspace/data/models/ckpt/qwen2.5-coder-0.5b-int8-wo \
  --output_dir /workspace/data/models/engines/qwen2.5-coder-0.5b-int8-wo \
  --gemm_plugin float16 --gpt_attention_plugin float16 \
  --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
  --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
  --gather_generation_logits \
  --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
```

#### 3. Convert & Build Target Engine — Option A (`Qwen2.5-Coder-7B`, INT4-GPTQ, `K <= 8`)

```bash
python3 scripts/convert_qwen_checkpoint.py \
  --model_dir /workspace/data/models/hf/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4 \
  --output_dir /workspace/data/models/ckpt/qwen2.5-coder-7b-int4-gptq \
  --dtype float16 --use_weight_only --weight_only_precision int4_gptq --per_group

trtllm-build \
  --checkpoint_dir /workspace/data/models/ckpt/qwen2.5-coder-7b-int4-gptq \
  --output_dir /workspace/data/models/engines/qwen2.5-coder-7b-int4-gptq \
  --gemm_plugin float16 --gpt_attention_plugin float16 \
  --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
  --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
  --speculative_decoding_mode draft_tokens_external --max_draft_len 8 \
  --gather_generation_logits \
  --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
```

#### 4. Convert & Build Target Engine — Option B (`Qwen2.5-Coder-3B`, INT8-WO, `K <= 8`)

```bash
python3 scripts/convert_qwen_checkpoint.py \
  --model_dir /workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct \
  --output_dir /workspace/data/models/ckpt/qwen2.5-coder-3b-int8-wo \
  --dtype float16 --use_weight_only --weight_only_precision int8

trtllm-build \
  --checkpoint_dir /workspace/data/models/ckpt/qwen2.5-coder-3b-int8-wo \
  --output_dir /workspace/data/models/engines/qwen2.5-coder-3b-int8-wo \
  --gemm_plugin float16 --gpt_attention_plugin float16 \
  --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
  --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
  --speculative_decoding_mode draft_tokens_external --max_draft_len 8 \
  --gather_generation_logits \
  --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
```

</details>

<details>
<summary><strong>Manual Step-by-Step Commands: Jetson Orin Nano Super 8 GB (TRT-LLM 0.12.0 — 0.5B Draft + 3B Target)</strong></summary>

#### 1. Download HuggingFace Checkpoints (Inside Docker)

```bash
huggingface-cli download Qwen/Qwen2.5-Coder-0.5B-Instruct \
  --local-dir /workspace/data/models/hf/Qwen2.5-Coder-0.5B-Instruct

huggingface-cli download Qwen/Qwen2.5-Coder-3B-Instruct \
  --local-dir /workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct
```

#### 2. Convert & Build Draft Engine (`Qwen2.5-Coder-0.5B`, INT8-WO)

```bash
python3 scripts/convert_qwen_checkpoint.py \
  --model_dir /workspace/data/models/hf/Qwen2.5-Coder-0.5B-Instruct \
  --output_dir /workspace/data/models/ckpt/qwen2.5-coder-0.5b-int8-wo \
  --dtype float16 --use_weight_only --weight_only_precision int8 --workers 1

trtllm-build \
  --checkpoint_dir /workspace/data/models/ckpt/qwen2.5-coder-0.5b-int8-wo \
  --output_dir /workspace/data/models/engines/qwen2.5-coder-0.5b-int8-wo \
  --gemm_plugin float16 --gpt_attention_plugin float16 \
  --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
  --multiple_profiles disable --remove_input_padding enable \
  --gather_generation_logits \
  --max_batch_size 1 --max_seq_len 2048 --max_num_tokens 512 --opt_num_tokens 1 \
  --workers 1
```

#### 3. Convert & Build Target Engine (`Qwen2.5-Coder-3B`, INT8-WO, `K <= 8`)

`scripts/convert_qwen_checkpoint.py` automatically clones tied `vocab_embedding`/`lm_head` storage so `--load_model_on_cpu` saves cleanly under `TRT-LLM 0.12.0`:

```bash
python3 scripts/convert_qwen_checkpoint.py \
  --model_dir /workspace/data/models/hf/Qwen2.5-Coder-3B-Instruct \
  --output_dir /workspace/data/models/ckpt/qwen2.5-coder-3b-int8-wo \
  --dtype float16 --use_weight_only --weight_only_precision int8 \
  --load_model_on_cpu --workers 1

trtllm-build \
  --checkpoint_dir /workspace/data/models/ckpt/qwen2.5-coder-3b-int8-wo \
  --output_dir /workspace/data/models/engines/qwen2.5-coder-3b-int8-wo \
  --gemm_plugin float16 --gpt_attention_plugin float16 \
  --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
  --multiple_profiles disable --remove_input_padding enable \
  --speculative_decoding_mode draft_tokens_external --max_draft_len 8 \
  --gather_generation_logits \
  --max_batch_size 1 --max_seq_len 2048 --max_num_tokens 512 --opt_num_tokens 8 \
  --builder_opt 1 --workers 1
```

*(Note: Flush host page cache with `sudo sh -c 'sync && echo 3 > /proc/sys/vm/drop_caches'` before `trtllm-build` and before inference for maximum UMA headroom.)*

</details>

---

## Usage

```bash
./MultiEngineSpeculativeDecoding \
  -e /workspace/data/models/engines/qwen2.5-coder-7b-int4-gptq/rank0.engine \
  -d /workspace/data/models/engines/qwen2.5-coder-0.5b-int8-wo/rank0.engine \
  -t /workspace/data/models/hf/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4 \
  -o /workspace/data/output \
  --mode all --max-len 1024 --stop-on-eos -k 6 -g --ngram \
  -p "Write a C++17 RAII wrapper for a CUDA stream:"
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-e, --engine` | *(required)* | Path to Target `rank0.engine` (e.g., 7B INT4-GPTQ or 3B INT8-WO) |
| `-d, --draft` | *(required)* | Path to Draft `rank0.engine` (e.g., 0.5B INT8-WO) |
| `-o, --output` | *(required)* | Directory for telemetry reports and generated text files |
| `-t, --tokenizer` | `.../Qwen2.5-Coder-3B-Instruct` | HuggingFace directory containing `vocab.json` and `merges.txt` |
| `-m, --mode` | `all` | `draft` \| `target` \| `spec` \| `all` |
| `-k, --draft-k` | `5` | Draft tokens proposed per speculative step (clamped to engine `MaxDraftLen`) |
| `-g, --gpu-verify` | `false` | Enable Single-Sync GPU pipeline (`VerificationKernels.cu` + fused catch-up) |
| `--ngram` | `false` | Enable CPU Prompt-Lookup / N-Gram pre-drafter (`--ngram-min 3 --ngram-max 4`) |
| `--max-len` | `256` | Maximum new tokens to generate |
| `--stop-on-eos` | `false` | Stop immediately on `<|im_end|>` or `<|endoftext|>` |
| `-p, --prompt` | C++17 RAII prompt | User prompt wrapped automatically in Qwen2.5 ChatML format |

---

## Roadmap & Future Work

1. **Stochastic Speculative Rejection Sampling (`--temperature` / `--top-p` / `--top-k`):** Extend `VerificationKernels.cu` from greedy verification to lossless GPU rejection sampling with Philox RNG and residual distribution resampling (`max(0, p - q)`), unlocking non-greedy chat and reasoning workloads.
2. **OpenAI-Compatible Streaming HTTP Server (`/v1/chat/completions` + SSE):** Embed a lightweight C++17 HTTP server (`cpp-httplib`) with token-streaming callbacks, UTF-8 boundary buffering, multi-turn ChatML formatting, and KV prefix reuse so the runtime drops directly into Open WebUI, Continue.dev, Cline, and standard OpenAI SDKs.
3. **Asymmetric Multi-GPU Tensor Parallelism (`TP=1` Draft + `TP=2` Target via MPI/NCCL):** Keep the lightweight `0.5B` Draft engine single-rank on Rank 0 while sharding `7B`/`14B` Target engines across 2 GPUs, using single-sync `ncclBroadcast` for draft proposals and optional distributed ArgMax (`ncclAllGather` on top-1 pairs instead of full-vocabulary logits).
4. **Next-Gen Architectures (`Qwen3` / `Qwen4`) via NVIDIA TensorRT Edge-LLM & Profile-Guided CUDA Graphs:** Explore NVIDIA's pure-C++ TensorRT Edge-LLM stack (EAGLE3 / DFlash / JetSpec) for `Qwen3` and `Qwen4` edge/desktop deployment, alongside `nsys`-guided CUDA Graph capture for fixed-shape 1-token Draft steps.

---

## License

This project is licensed under the [MIT License](LICENSE). Model weights (e.g., Qwen2.5-Coder) and TensorRT-LLM runtime libraries are governed by their respective upstream licenses.