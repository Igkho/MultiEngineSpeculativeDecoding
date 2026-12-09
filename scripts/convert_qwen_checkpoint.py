#!/usr/bin/env python3
"""
Portable wrapper around TensorRT-LLM's Qwen convert_checkpoint.py.

1. Auto-discovers examples/qwen/convert_checkpoint.py across both x86_64
   (TRT-LLM 1.2.0) and Jetson (TRT-LLM 0.12.0) containers.
2. Works around a TRT-LLM 0.12.0 safetensors bug on tied-embedding models
   (e.g., Qwen2.5-Coder-3B with --load_model_on_cpu on 8 GB Jetson UMA)
   where vocab_embedding.weight and lm_head.weight alias the same storage.
"""

import argparse
import glob
import os
import runpy
import sys
import safetensors.torch as st


def find_qwen_converter() -> str:
    search_roots = [
        "/app/tensorrt_llm/examples",
        "/opt/TensorRT-LLM/examples",
        "/opt",
    ]
    for root in search_roots:
        if not os.path.isdir(root):
            continue
        pattern = os.path.join(root, "**", "*qwen*", "convert_checkpoint.py")
        matches = sorted(glob.glob(pattern, recursive=True))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        "Could not locate TensorRT-LLM's Qwen convert_checkpoint.py. "
        "Pass --trtllm-script /path/to/convert_checkpoint.py explicitly."
    )


def install_safe_safetensors_save() -> None:
    orig_save_file = st.save_file

    def _safe_save_file(tensors, filename, metadata=None):
        seen_ptrs = set()
        deduped = {}
        for name, tensor in tensors.items():
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            ptr = (
                tensor.untyped_storage().data_ptr()
                if hasattr(tensor, "untyped_storage")
                else tensor.data_ptr()
            )
            if ptr in seen_ptrs:
                tensor = tensor.clone()
                ptr = (
                    tensor.untyped_storage().data_ptr()
                    if hasattr(tensor, "untyped_storage")
                    else tensor.data_ptr()
                )
            seen_ptrs.add(ptr)
            deduped[name] = tensor
        return orig_save_file(deduped, filename, metadata=metadata)

    st.save_file = _safe_save_file


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--trtllm-script", default=None)
    known, forwarded = parser.parse_known_args()

    script_path = known.trtllm_script or find_qwen_converter()
    print(f"[convert_qwen_checkpoint] Using converter: {script_path}", flush=True)

    install_safe_safetensors_save()
    sys.argv = [script_path, *forwarded]
    runpy.run_path(script_path, run_name="__main__")


if __name__ == "__main__":
    main()