#include "PerformanceTimer.h"

#include <algorithm>
#include <iomanip>

using namespace cuda;

namespace mespdec {

CudaError GpuTimer::Initialize() {
    // Must use cudaEventDefault (not cudaEventDisableTiming) to measure GPU kernel durations
    CUDA_TRY(CudaEvent::Create(start_evt_, cudaEventDefault));
    CUDA_TRY(CudaEvent::Create(stop_evt_, cudaEventDefault));
    return CudaError();
}

CudaError GpuTimer::Start(cudaStream_t stream) {
    CUDA_TRY(cudaEventRecord(*start_evt_, stream));
    return CudaError();
}

CudaError GpuTimer::Stop(cudaStream_t stream) {
    CUDA_TRY(cudaEventRecord(*stop_evt_, stream));
    return CudaError();
}

CudaError GpuTimer::ElapsedMs(float& out_ms, bool sync_event) const {
    if (sync_event) {
        CUDA_TRY(cudaEventSynchronize(*stop_evt_));
    }
    CUDA_TRY(cudaEventElapsedTime(&out_ms, *start_evt_, *stop_evt_));
    return CudaError();
}

void GenerationResult::PrintReport(std::ostream& os, double baseline_tok_per_sec) const {
    const double total_ms = elapsed_seconds * 1000.0;
    const double active_ms = std::max(0.0001, prefill_ms + draft_forward_ms +
                                              target_forward_ms + draft_catchup_ms +
                                              sample_d2h_ms);

    os << "\n============================================================\n";
    os << "  TELEMETRY REPORT: " << mode_label << "\n";
    os << "  Verification Path: "
       << (used_gpu_verify ? "GPU Single-Sync Pipeline (VerificationKernels.cu + Fused Catch-up)"
                           : "CPU (Standard Host D2H Logits + std::max_element)") << "\n";
    if (!used_gpu_verify && used_stochastic_cpu_fallback) {
        os << "  [WARN] Stochastic CPU fallback active (use -g for single-sync GPU speed).\n";
    }
    os << "============================================================\n";
    os << std::fixed << std::setprecision(2);
    os << "  Prompt Tokens:           " << prompt_tokens_count << "\n";
    os << "  Generated Tokens:        " << output_tokens.size() << "\n";
    os << "  Total Steps:             " << total_steps << "\n";
    os << "  Total Wall Time:         " << total_ms << " ms ("
       << elapsed_seconds << " s)\n";
    os << "  Prefill Latency (TTFT):  " << prefill_ms << " ms\n";
    os << "  Decode Loop Time:        " << decode_ms << " ms\n";
    os << "  Overall Throughput:      " << tokens_per_sec << " tok/s\n";
    os << "  Decode-Only Throughput:  " << decode_tokens_per_sec << " tok/s\n";
    os << "  Avg Latency / Token:     " << ms_per_token << " ms/tok\n";
    os << "  Avg Latency / Step:      " << ms_per_step << " ms/step\n";

    if (baseline_tok_per_sec > 0.0) {
        os << "  Speedup vs Target-Only:  "
           << (tokens_per_sec / baseline_tok_per_sec) << "x\n";
    }

    if (drafted_tokens > 0) {
        os << "\n  --- Speculative Decoding Characteristics (K=" << draft_k << ") ---\n";
        os << "  Tokens per Step:         " << tokens_per_step << " tok/step\n";
        os << "  Draft Acceptance Rate:   " << accepted_tokens << " / " << drafted_tokens
           << " (" << acceptance_rate_pct << "%)\n";
        if (ngram_steps > 0) {
            double ngram_acc_pct = (ngram_drafted_tokens > 0)
                                       ? (100.0 * ngram_accepted_tokens / ngram_drafted_tokens)
                                       : 0.0;
            os << "  N-Gram Pre-Drafter Hits: " << ngram_steps << " / " << total_steps
               << " steps | Accepted: " << ngram_accepted_tokens << " / " << ngram_drafted_tokens
               << " (" << ngram_acc_pct << "%) | CPU Lookup: "
               << (ngram_lookup_ms * 1000.0) << " us total\n";
        }
        os << "  Acceptance Distribution (steps accepting n draft tokens):\n";
        for (size_t n = 0; n < acceptance_histogram.size(); ++n) {
            double pct = (total_steps > 0)
                             ? (100.0 * acceptance_histogram[n] / total_steps)
                             : 0.0;
            os << "    [" << n << " accepted]: " << std::setw(4)
               << acceptance_histogram[n] << " steps ("
               << std::setw(5) << pct << "%)\n";
        }
    }

    os << "\n  --- Stage Breakdown (Share of Active Work) ---\n";
    auto print_stage = [&](const char* name, double ms) {
        if (ms <= 0.0) return;
        double pct = (ms / active_ms) * 100.0;
        os << "  " << std::left << std::setw(25) << name << std::right
           << std::setw(8) << ms << " ms (" << std::setw(5) << pct << "%)\n";
    };
    print_stage("Prefill (Context):", prefill_ms);
    print_stage("Draft Forward (GPU):", draft_forward_ms);
    print_stage("Target Forward (GPU):", target_forward_ms);
    print_stage("Draft KV Catch-up (GPU):", draft_catchup_ms);
    print_stage(used_gpu_verify ? "GPU Verify + ArgMax:" : "Logits D2H + ArgMax:", sample_d2h_ms);
    os << "============================================================\n";
}

} // namespace mespdec
