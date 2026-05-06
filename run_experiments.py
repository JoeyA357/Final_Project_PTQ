"""
run_experiments.py — Full Experimental Pipeline (Enhanced)
==========================================================

EXPERIMENTAL DESIGN:
====================

Research Question:
    Does keeping the most quantization-sensitive transformer blocks in FP16
    outperform uniform quantization at the same average bit-width?

Models: OPT-125M, OPT-350M

Experiments:
    Phase 1: FP16 baseline on all datasets (WikiText-2, PTB, C4)
    Phase 2: Uniform RTN baselines at W8, W4, W3 (group_size=128)
    Phase 3: Group size ablation: W4 at g64 vs g128
    Phase 4: Quantization error norms (proxy metric, no forward pass needed)
    Phase 5: Sensitivity profiling (one block at a time on validation set)
    Phase 6: Mixed-precision experiments:
        - Top-k blocks protected (k=1,2,4) with W3 base
        - Bottom-k blocks protected (k=2) — control: protects LEAST sensitive
        - Random-k blocks protected (k=1,2,4) — control: does ranking matter?
        - Top-k with W4 base (k=1,2) — does protection help at 4-bit?
    Phase 6b: Block-0-enforced mixed-precision (NEW)
    Phase 7: Results summary with multi-dataset comparison

Metrics:
    - WikiText-2 test perplexity (primary, comparable to GPTQ Table 10)
    - PTB test perplexity (secondary, comparable to GPTQ Table 11)
    - C4 validation perplexity (OOD test, comparable to GPTQ Table 12)
    - Average bits per parameter (for fair comparison)
    - Per-layer quantization error norms (proxy, no forward pass needed)

Ablations:
    - Sensitivity-guided vs random vs bottom-k block selection
    - Varying k (1, 2, 4) — diminishing returns analysis
    - g64 vs g128 group size
    - W3 vs W4 base quantization with protection
    - Block-0 enforcement vs sensitivity-only selection at matched budget

REPRODUCIBILITY DETAILS:
    - Random seed: 42 (calibration data), 123 (random block selection)
    - Calibration: 128 sequences of 2048 tokens from WikiText-2 train
    - Evaluation: non-overlapping 2048-token chunks (standard GPTQ protocol)
    - All code uses PyTorch + HuggingFace Transformers

USAGE:
    python run_experiments.py --model facebook/opt-125m --device cuda
    python run_experiments.py --model facebook/opt-350m --device cuda
    python run_experiments.py --model facebook/opt-125m --device cpu  # slower
"""

import argparse
import json
import os
import time
from collections import OrderedDict
from datetime import datetime

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from quantize_utils import (
    quantize_model_uniform,
    compute_model_bits,
    compute_quantization_error,
)
from evaluate import evaluate_perplexity, evaluate_all_datasets
from sensitivity import (
    profile_layer_sensitivity,
    get_top_k_sensitive_layers,
    get_random_layers,
    get_bottom_k_sensitive_layers,
    get_top_k_with_block0,
    get_random_with_block0,
)


def load_model_and_tokenizer(model_name, device="cuda"):
    """Load model in FP16 (or FP32 on CPU)."""
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    dtype = torch.float16 if device == "cuda" else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
    )

    if device == "cpu":
        model = model.to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded: {n_params:,} parameters, device={device}, dtype={dtype}")
    return model, tokenizer


def run_single_experiment(model_name, bits, group_size, skip_layers, label,
                          device, max_length, datasets=None):
    """
    Run one quantization experiment with multi-dataset evaluation.

    Returns:
        result: dict with all metrics
    """
    if datasets is None:
        datasets = ["wikitext2"]

    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT: {label}")
    print(f"  Model: {model_name}, Bits: {bits}, Group: {group_size}")
    print(f"  Protected layers: {skip_layers or 'none'}")
    print(f"  Datasets: {datasets}")
    print(f"{'=' * 70}")

    model, tokenizer = load_model_and_tokenizer(model_name, device)

    # Compute average bits
    avg_bits, total_params, bit_details = compute_model_bits(
        model, bits_quantized=bits, skip_layers=skip_layers
    )
    print(f"  Average bits: {avg_bits:.2f}, FP16 params: {bit_details['fp16_params']:,}, "
          f"Quantized params: {bit_details['quantized_params']:,}")

    # Apply quantization
    if bits < 16:
        quantized_names, skipped_names = quantize_model_uniform(
            model, bits=bits, group_size=group_size, skip_layers=skip_layers
        )
        print(f"  Quantized {len(quantized_names)} layers, skipped {len(skipped_names)}")
    else:
        print("  No quantization (FP16 baseline)")

    # Evaluate on all requested datasets
    start_time = time.time()
    ppl_results = {}
    for ds in datasets:
        try:
            ds_split = "test" if ds != "c4" else "validation"
            ppl, nll = evaluate_perplexity(
                model, tokenizer, device=device,
                max_length=max_length, dataset_name=ds,
                dataset_split=ds_split, batch_size=1
            )
            ppl_results[ds] = {"perplexity": round(ppl, 2), "nll": round(nll, 4)}
        except Exception as e:
            print(f"  WARNING: Failed on {ds}: {e}")
            ppl_results[ds] = {"perplexity": None, "nll": None}

    eval_time = time.time() - start_time

    result = {
        "label": label,
        "model": model_name,
        "bits_base": bits,
        "group_size": group_size,
        "avg_bits": round(avg_bits, 2),
        "skip_layers": skip_layers or [],
        "ppl": ppl_results,
        # Keep top-level perplexity for backward compat (WikiText-2)
        "perplexity": ppl_results.get("wikitext2", {}).get("perplexity"),
        "eval_time_seconds": round(eval_time, 1),
        "total_params": total_params,
    }

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    return result


def run_full_pipeline(model_name, device="cuda", max_length=2048,
                      output_dir="results"):
    """Run the complete experimental pipeline for one model."""
    os.makedirs(output_dir, exist_ok=True)
    model_short = model_name.split("/")[-1]
    all_results = []

    # Datasets for evaluation
    # All main experiments use all 3 datasets; group size ablation uses wiki only
    all_datasets = ["wikitext2", "ptb", "c4"]

    # =====================================================================
    # PHASE 1: FP16 Baseline (all datasets)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 1: FP16 BASELINE")
    print(f"{'#' * 70}")

    result = run_single_experiment(
        model_name, bits=16, group_size=128, skip_layers=None,
        label=f"{model_short}_FP16",
        device=device, max_length=max_length, datasets=all_datasets
    )
    all_results.append(result)

    # =====================================================================
    # PHASE 2: Uniform RTN Baselines (W8, W4, W3 with g128)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 2: UNIFORM RTN BASELINES")
    print(f"{'#' * 70}")

    for bits in [8, 4, 3]:
        result = run_single_experiment(
            model_name, bits=bits, group_size=128, skip_layers=None,
            label=f"{model_short}_RTN_W{bits}_g128",
            device=device, max_length=max_length, datasets=all_datasets
        )
        all_results.append(result)

    # =====================================================================
    # PHASE 3: Group Size Ablation (g64 vs g128 at W4)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 3: GROUP SIZE ABLATION")
    print(f"{'#' * 70}")

    result = run_single_experiment(
        model_name, bits=4, group_size=64, skip_layers=None,
        label=f"{model_short}_RTN_W4_g64",
        device=device, max_length=max_length, datasets=["wikitext2"]
    )
    all_results.append(result)

    # =====================================================================
    # PHASE 4: Quantization Error Norms (no forward pass needed)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 4: QUANTIZATION ERROR NORMS")
    print(f"{'#' * 70}")

    model, tokenizer = load_model_and_tokenizer(model_name, device)
    error_results = {}
    for bits in [4, 3]:
        errors = compute_quantization_error(model, bits=bits, group_size=128)
        error_results[f"W{bits}_g128"] = {
            name: {k: v for k, v in info.items()} for name, info in errors.items()
        }
        print(f"\n  W{bits} g128 — Top 5 layers by relative error:")
        ranked = sorted(errors.items(), key=lambda x: x[1]["relative_error"], reverse=True)
        for name, info in ranked[:5]:
            print(f"    {name}: rel_err={info['relative_error']:.4f}, "
                  f"max_err={info['max_error']:.4f}")

    error_path = os.path.join(output_dir, f"{model_short}_quant_errors.json")
    with open(error_path, "w") as f:
        json.dump(error_results, f, indent=2)
    print(f"\n  Error norms saved to {error_path}")

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    # =====================================================================
    # PHASE 5: Sensitivity Profiling
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 5: SENSITIVITY PROFILING")
    print(f"{'#' * 70}")

    model, tokenizer = load_model_and_tokenizer(model_name, device)

    sensitivity_path = os.path.join(output_dir, f"{model_short}_sensitivity_W4.json")
    sensitivity_results, baseline_ppl = profile_layer_sensitivity(
        model, tokenizer, bits=4, group_size=128,
        device=device, max_length=max_length,
        eval_split="validation",
        save_path=sensitivity_path,
    )

    del model, tokenizer
    if device == "cuda":
        torch.cuda.empty_cache()

    # =====================================================================
    # PHASE 6: Mixed-Precision Experiments (THE CONTRIBUTION)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 6: MIXED-PRECISION EXPERIMENTS")
    print(f"{'#' * 70}")

    base_bits = 3  # W3 is where uniform methods struggle most

    for k in [1, 2, 4]:
        # --- Top-k: sensitivity-guided ---
        top_k_blocks = get_top_k_sensitive_layers(
            sensitivity_results, k=k, return_block_names=True
        )
        result = run_single_experiment(
            model_name, bits=base_bits, group_size=128,
            skip_layers=top_k_blocks,
            label=f"{model_short}_MIXED_W{base_bits}_protect_top{k}",
            device=device, max_length=max_length, datasets=all_datasets
        )
        all_results.append(result)

        # --- Random-k: control ---
        random_blocks = get_random_layers(
            sensitivity_results, k=k, seed=42, return_block_names=True
        )
        result = run_single_experiment(
            model_name, bits=base_bits, group_size=128,
            skip_layers=random_blocks,
            label=f"{model_short}_MIXED_W{base_bits}_protect_random{k}",
            device=device, max_length=max_length, datasets=all_datasets
        )
        all_results.append(result)

    # --- Bottom-k: protect LEAST sensitive (k=2) ---
    bottom_blocks = get_bottom_k_sensitive_layers(
        sensitivity_results, k=2, return_block_names=True
    )
    result = run_single_experiment(
        model_name, bits=base_bits, group_size=128,
        skip_layers=bottom_blocks,
        label=f"{model_short}_MIXED_W{base_bits}_protect_bottom2",
        device=device, max_length=max_length, datasets=all_datasets
    )
    all_results.append(result)

    # --- Top-k with W4 base (k=1,2) ---
    for k in [1, 2]:
        top_k_blocks = get_top_k_sensitive_layers(
            sensitivity_results, k=k, return_block_names=True
        )
        result = run_single_experiment(
            model_name, bits=4, group_size=128,
            skip_layers=top_k_blocks,
            label=f"{model_short}_MIXED_W4_protect_top{k}",
            device=device, max_length=max_length, datasets=["wikitext2"]
        )
        all_results.append(result)

    # =====================================================================
    # PHASE 6b: Block-0-Enforced Mixed-Precision (NEW)
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("PHASE 6b: BLOCK-0-ENFORCED MIXED-PRECISION")
    print(f"{'#' * 70}")

    for k in [1, 3]:
        # Top-k with block 0 enforced (total protected = k+1)
        blocks = get_top_k_with_block0(
            sensitivity_results, k=k, return_block_names=True
        )
        result = run_single_experiment(
            model_name, bits=base_bits, group_size=128,
            skip_layers=blocks,
            label=f"{model_short}_MIXED_W{base_bits}_protect_top{k}_plus_B0",
            device=device, max_length=max_length, datasets=all_datasets
        )
        all_results.append(result)

        # Random-k with block 0 enforced (control)
        blocks = get_random_with_block0(
            sensitivity_results, k=k, seed=42, return_block_names=True
        )
        result = run_single_experiment(
            model_name, bits=base_bits, group_size=128,
            skip_layers=blocks,
            label=f"{model_short}_MIXED_W{base_bits}_protect_random{k}_plus_B0",
            device=device, max_length=max_length, datasets=all_datasets
        )
        all_results.append(result)

    # =====================================================================
    # PHASE 7: Results Summary
    # =====================================================================
    print(f"\n\n{'#' * 70}")
    print("RESULTS SUMMARY")
    print(f"{'#' * 70}")

    # Multi-dataset table
    print(f"\n{'Label':<45} {'Bits':>6} {'Wiki2':>8} {'PTB':>8} "
          f"{'C4':>8} {'Time':>8}")
    print("-" * 90)
    for r in all_results:
        wiki = r["ppl"].get("wikitext2", {}).get("perplexity", "—")
        ptb = r["ppl"].get("ptb", {}).get("perplexity", "—")
        c4 = r["ppl"].get("c4", {}).get("perplexity", "—")
        wiki_s = f"{wiki:.2f}" if isinstance(wiki, (int, float)) else str(wiki)
        ptb_s = f"{ptb:.2f}" if isinstance(ptb, (int, float)) else str(ptb)
        c4_s = f"{c4:.2f}" if isinstance(c4, (int, float)) else str(c4)
        print(f"{r['label']:<45} {r['avg_bits']:>6.2f} {wiki_s:>8} "
              f"{ptb_s:>8} {c4_s:>8} {r['eval_time_seconds']:>7.1f}s")

    # Save all results
    results_path = os.path.join(output_dir, f"{model_short}_all_results.json")
    with open(results_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "model": model_name,
            "device": device,
            "max_length": max_length,
            "reproducibility": {
                "calibration_seed": 42,
                "random_block_seed": 42,
                "calibration_source": "wikitext-2-raw-v1 train",
                "calibration_samples": 128,
                "calibration_seq_length": max_length,
                "eval_protocol": "non-overlapping chunks, full context window",
            },
            "results": all_results,
        }, f, indent=2)

    print(f"\nAll results saved to {results_path}")
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description="Run PTQ sensitivity-guided mixed-precision experiments"
    )
    parser.add_argument("--model", type=str, default="facebook/opt-125m",
                        choices=["facebook/opt-125m", "facebook/opt-350m"],
                        help="Model to evaluate")
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    if args.device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print(f"\n{'=' * 70}")
    print("EXPERIMENT CONFIGURATION")
    print(f"{'=' * 70}")
    print(f"  Model: {args.model}")
    print(f"  Device: {args.device}")
    print(f"  Seq length: {args.max_length}")
    print(f"  Seeds: calibration=42, random_blocks=42")
    print(f"  Datasets: WikiText-2 (test), PTB (test), C4 (validation)")
    print(f"  Output: {args.output_dir}/")

    run_full_pipeline(
        model_name=args.model,
        device=args.device,
        max_length=args.max_length,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()