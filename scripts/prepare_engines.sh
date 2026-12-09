#!/usr/bin/env bash
set -euo pipefail

# End-to-end HuggingFace download -> TRT-LLM checkpoint conversion -> trtllm-build
# Supports both Desktop x86_64 (TRT-LLM 1.2.0: 0.5B + 7B/3B) and Jetson Orin Nano 8 GB (TRT-LLM 0.12.0: 0.5B + 3B).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARCH="$(uname -m)"

PLATFORM="auto"
TARGET="auto"
MODELS_DIR="/workspace/data/models"
MAX_DRAFT_LEN=8
SKIP_DOWNLOAD=0

usage() {
    cat <<EOF
Usage: $0 [OPTIONS]
  --platform <pc|jetson>   Target platform profile (default: auto-detected from uname -m)
  --target <3b|7b|all>     Target model(s) to build alongside 0.5B Draft (default: 7b on pc, 3b on jetson)
  --models-dir <path>      Root directory for hf/, ckpt/, engines/ (default: /workspace/data/models)
  --max-draft-len <int>    Compiled speculative MaxDraftLen for Target engine (default: 8)
  --skip-download          Skip huggingface-cli download step
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --platform)      PLATFORM="$2"; shift 2 ;;
        --target)        TARGET="$2"; shift 2 ;;
        --models-dir)    MODELS_DIR="$2"; shift 2 ;;
        --max-draft-len) MAX_DRAFT_LEN="$2"; shift 2 ;;
        --skip-download) SKIP_DOWNLOAD=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "$PLATFORM" == "auto" ]]; then
    [[ "$ARCH" == "aarch64" ]] && PLATFORM="jetson" || PLATFORM="pc"
fi

if [[ "$TARGET" == "auto" ]]; then
    [[ "$PLATFORM" == "jetson" ]] && TARGET="3b" || TARGET="7b"
fi

if [[ "$PLATFORM" == "jetson" && "$TARGET" != "3b" ]]; then
    echo "[ERROR] Qwen2.5-Coder-7B-INT4-GPTQ cannot compile locally on Jetson Orin Nano 8 GB UMA (~7.9 GiB unswappable NvMap > 7.44 GiB RAM)." >&2
    echo "        Use --target 3b on Orin Nano 8 GB, or --platform pc on x86_64." >&2
    exit 1
fi

HF_DIR="${MODELS_DIR}/hf"
CKPT_DIR="${MODELS_DIR}/ckpt"
ENG_DIR="${MODELS_DIR}/engines"
mkdir -p "$HF_DIR" "$CKPT_DIR" "$ENG_DIR"

download_hf() {
    local repo="$1"
    local dest="$2"
    if [[ "$SKIP_DOWNLOAD" -eq 1 ]]; then
        echo "[Skip Download] $repo"
        return
    fi
    if [[ -f "$dest/config.json" ]] && compgen -G "$dest/*.safetensors" > /dev/null; then
        echo "[Cached] $dest already exists, skipping download."
        return
    fi
    if command -v huggingface-cli >/dev/null 2>&1; then
        huggingface-cli download "$repo" --local-dir "$dest"
    elif command -v hf >/dev/null 2>&1; then
        hf download "$repo" --local-dir "$dest"
    else
        echo "[ERROR] Neither huggingface-cli nor hf found. Install with: pip3 install -U 'huggingface_hub[cli]'" >&2
        exit 1
    fi
}

build_draft_05b() {
    local hf_path="${HF_DIR}/Qwen2.5-Coder-0.5B-Instruct"
    local ckpt_path="${CKPT_DIR}/qwen2.5-coder-0.5b-int8-wo"
    local eng_path="${ENG_DIR}/qwen2.5-coder-0.5b-int8-wo"

    download_hf "Qwen/Qwen2.5-Coder-0.5B-Instruct" "$hf_path"

    if [[ "$PLATFORM" == "jetson" ]]; then
        python3 "${SCRIPT_DIR}/convert_qwen_checkpoint.py" \
            --model_dir "$hf_path" \
            --output_dir "$ckpt_path" \
            --dtype float16 \
            --use_weight_only --weight_only_precision int8 \
            --workers 1

        trtllm-build \
            --checkpoint_dir "$ckpt_path" \
            --output_dir "$eng_path" \
            --gemm_plugin float16 --gpt_attention_plugin float16 \
            --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
            --multiple_profiles disable --remove_input_padding enable \
            --gather_generation_logits \
            --max_batch_size 1 --max_seq_len 2048 --max_num_tokens 512 --opt_num_tokens 1 \
            --workers 1
    else
        python3 "${SCRIPT_DIR}/convert_qwen_checkpoint.py" \
            --model_dir "$hf_path" \
            --output_dir "$ckpt_path" \
            --dtype float16 \
            --use_weight_only --weight_only_precision int8

        trtllm-build \
            --checkpoint_dir "$ckpt_path" \
            --output_dir "$eng_path" \
            --gemm_plugin float16 --gpt_attention_plugin float16 \
            --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
            --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
            --gather_generation_logits \
            --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
    fi
}

build_target_3b() {
    local hf_path="${HF_DIR}/Qwen2.5-Coder-3B-Instruct"
    local ckpt_path="${CKPT_DIR}/qwen2.5-coder-3b-int8-wo"
    local eng_path="${ENG_DIR}/qwen2.5-coder-3b-int8-wo"

    download_hf "Qwen/Qwen2.5-Coder-3B-Instruct" "$hf_path"

    if [[ "$PLATFORM" == "jetson" ]]; then
        python3 "${SCRIPT_DIR}/convert_qwen_checkpoint.py" \
            --model_dir "$hf_path" \
            --output_dir "$ckpt_path" \
            --dtype float16 \
            --use_weight_only --weight_only_precision int8 \
            --load_model_on_cpu --workers 1

        trtllm-build \
            --checkpoint_dir "$ckpt_path" \
            --output_dir "$eng_path" \
            --gemm_plugin float16 --gpt_attention_plugin float16 \
            --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
            --multiple_profiles disable --remove_input_padding enable \
            --speculative_decoding_mode draft_tokens_external --max_draft_len "$MAX_DRAFT_LEN" \
            --gather_generation_logits \
            --max_batch_size 1 --max_seq_len 2048 --max_num_tokens 512 --opt_num_tokens "$MAX_DRAFT_LEN" \
            --builder_opt 1 --workers 1
    else
        python3 "${SCRIPT_DIR}/convert_qwen_checkpoint.py" \
            --model_dir "$hf_path" \
            --output_dir "$ckpt_path" \
            --dtype float16 \
            --use_weight_only --weight_only_precision int8

        trtllm-build \
            --checkpoint_dir "$ckpt_path" \
            --output_dir "$eng_path" \
            --gemm_plugin float16 --gpt_attention_plugin float16 \
            --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
            --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
            --speculative_decoding_mode draft_tokens_external --max_draft_len "$MAX_DRAFT_LEN" \
            --gather_generation_logits \
            --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
    fi
}

build_target_7b() {
    local hf_path="${HF_DIR}/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4"
    local ckpt_path="${CKPT_DIR}/qwen2.5-coder-7b-int4-gptq"
    local eng_path="${ENG_DIR}/qwen2.5-coder-7b-int4-gptq"

    download_hf "Qwen/Qwen2.5-Coder-7B-Instruct-GPTQ-Int4" "$hf_path"

    python3 "${SCRIPT_DIR}/convert_qwen_checkpoint.py" \
        --model_dir "$hf_path" \
        --output_dir "$ckpt_path" \
        --dtype float16 \
        --use_weight_only --weight_only_precision int4_gptq --per_group

    trtllm-build \
        --checkpoint_dir "$ckpt_path" \
        --output_dir "$eng_path" \
        --gemm_plugin float16 --gpt_attention_plugin float16 \
        --paged_kv_cache enable --tokens_per_block 32 --use_paged_context_fmha enable \
        --use_fused_mlp enable --multiple_profiles enable --remove_input_padding enable \
        --speculative_decoding_mode draft_tokens_external --max_draft_len "$MAX_DRAFT_LEN" \
        --gather_generation_logits \
        --max_batch_size 1 --max_input_len 2048 --max_seq_len 4096 --max_num_tokens 2048
}

echo "=== Preparing TensorRT-LLM Engines (platform=${PLATFORM}, target=${TARGET}, max_draft_len=${MAX_DRAFT_LEN}) ==="
build_draft_05b

case "$TARGET" in
    3b)  build_target_3b ;;
    7b)  build_target_7b ;;
    all) build_target_3b; build_target_7b ;;
    *)   echo "Invalid --target: $TARGET (expected 3b, 7b, or all)" >&2; exit 1 ;;
esac

echo "=== Build Complete ==="
ls -lh "${ENG_DIR}"/*/rank0.engine