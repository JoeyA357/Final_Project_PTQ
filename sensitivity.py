"""
sensitivity.py — Layer-wise Sensitivity Profiling
==================================================

WHAT THIS MODULE DOES:

For each linear layer in the model:
1. Save the original FP16 weights
2. Quantize ONLY that one layer to the target bit-width (e.g., W4)
3. Measure WikiText-2 perplexity
4. Restore the original weights
5. Record: sensitivity[layer] = PPL_quantized - PPL_fp16

The layers with the highest sensitivity scores are the ones that cause
the most damage when quantized, these are the ones we'll protect in FP16
during our mixed-precision experiments.

WHY THIS IS A VALID SENSITIVITY METRIC:

This is essentially a first-order perturbation analysis. It directly
measures the quantity we care about: how much does quantizing this specific
layer hurt the model's output quality? It's related to but simpler than:
- The Hessian-based sensitivity in SqueezeLLM (second-order, more expensive)
- The block-wise error in SpQR (local, doesn't capture downstream effects)

Our metric captures the FULL downstream effect of quantizing each layer,
which is arguably more informative than local metrics, though more expensive
to compute.
"""

import torch
import torch.nn as nn
import copy
import json
import os
from collections import OrderedDict
from tqdm import tqdm

from quantize_utils import quantize_linear_layer
from evaluate import evaluate_perplexity


def get_layer_info(model, model_type="opt"):
    """
    Extract all quantizable linear layers and organize them by transformer block.

    For OPT models, the structure is:
        model.decoder.layers.{i}.self_attn.q_proj   (query projection)
        model.decoder.layers.{i}.self_attn.k_proj   (key projection)
        model.decoder.layers.{i}.self_attn.v_proj   (value projection)
        model.decoder.layers.{i}.self_attn.out_proj  (output projection)
        model.decoder.layers.{i}.fc1                 (FFN up-projection)
        model.decoder.layers.{i}.fc2                 (FFN down-projection)

    Returns:
        layer_info: OrderedDict mapping layer_name -> {module, num_params, block_idx, component}
    """
    layer_info = OrderedDict()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Parse the layer name to extract block index and component
            block_idx = None
            component = name.split(".")[-1]

            # Try to extract the block index from the name
            parts = name.split(".")
            for j, part in enumerate(parts):
                if part == "layers" and j + 1 < len(parts):
                    try:
                        block_idx = int(parts[j + 1])
                    except ValueError:
                        pass

            layer_info[name] = {
                "module": module,
                "num_params": module.weight.numel(),
                "block_idx": block_idx,
                "component": component,
                "shape": tuple(module.weight.shape),
            }

    return layer_info


def profile_layer_sensitivity(model, tokenizer, bits=4, group_size=128,
                               device="cuda", max_length=2048,
                               eval_split="validation",
                               save_path=None):
    """
    Profile the quantization sensitivity of each linear layer.

    For each layer:
    1. Quantize only that layer (all others stay FP16)
    2. Measure perplexity
    3. Restore original weights
    4. sensitivity = perplexity_with_this_layer_quantized - baseline_perplexity

    Args:
        model: HuggingFace OPT model (will be modified and restored in-place)
        tokenizer: Corresponding tokenizer
        bits: Bit-width to test sensitivity at
        group_size: Quantization group size
        device: "cuda" or "cpu"
        max_length: Context length for perplexity evaluation
        eval_split: "validation" for profiling (saves test set for final eval)
        save_path: If provided, save results to this JSON file

    Returns:
        sensitivity_results: OrderedDict mapping layer_name -> {
            "sensitivity": ppl_delta,
            "ppl_quantized": perplexity with this layer quantized,
            "ppl_baseline": baseline FP16 perplexity,
            "num_params": parameter count,
            "block_idx": transformer block index,
            "component": layer component name
        }
    """
    model.eval()
    model.to(device)

    # Step 1: Measure baseline FP16 perplexity
    print("=" * 60)
    print("STEP 1: Measuring baseline FP16 perplexity")
    print("=" * 60)
    baseline_ppl, _ = evaluate_perplexity(
        model, tokenizer, device=device,
        max_length=max_length, dataset_split=eval_split
    )
    print(f"Baseline FP16 perplexity: {baseline_ppl:.2f}\n")

    # Step 2: Get all linear layers
    layer_info = get_layer_info(model)
    print(f"Found {len(layer_info)} linear layers to profile\n")

    # Step 3: Profile each layer
    sensitivity_results = OrderedDict()

    for i, (name, info) in enumerate(layer_info.items()):
        print(f"\n{'=' * 60}")
        print(f"[{i+1}/{len(layer_info)}] Profiling: {name}")
        print(f"  Shape: {info['shape']}, Params: {info['num_params']:,}")
        print(f"  Block: {info['block_idx']}, Component: {info['component']}")
        print(f"{'=' * 60}")

        module = info["module"]

        # Save original weights
        original_weight = module.weight.data.clone()

        # Quantize this layer
        quantize_linear_layer(module, bits=bits, group_size=group_size)

        # Measure perplexity with this layer quantized
        ppl_quantized, _ = evaluate_perplexity(
            model, tokenizer, device=device,
            max_length=max_length, dataset_split=eval_split
        )

        # Restore original weights
        module.weight.data = original_weight

        # Record results
        sensitivity = ppl_quantized - baseline_ppl
        sensitivity_results[name] = {
            "sensitivity": sensitivity,
            "ppl_quantized": ppl_quantized,
            "ppl_baseline": baseline_ppl,
            "num_params": info["num_params"],
            "block_idx": info["block_idx"],
            "component": info["component"],
            "shape": list(info["shape"]),
        }

        print(f"  PPL with this layer quantized: {ppl_quantized:.2f}")
        print(f"  Sensitivity (delta): {sensitivity:.4f}")

    # Step 4: Rank by sensitivity
    ranked = sorted(sensitivity_results.items(),
                    key=lambda x: x[1]["sensitivity"], reverse=True)

    print(f"\n\n{'=' * 60}")
    print("SENSITIVITY RANKING (most sensitive first)")
    print(f"{'=' * 60}")
    print(f"{'Rank':<6} {'Layer':<50} {'Delta PPL':<12} {'Block':<8} {'Component'}")
    print("-" * 95)
    for rank, (name, res) in enumerate(ranked, 1):
        print(f"{rank:<6} {name:<50} {res['sensitivity']:>+10.4f} "
              f"{str(res['block_idx']):<8} {res['component']}")

    # Save results
    if save_path:
        # Convert to serializable format
        save_data = {
            "config": {
                "bits": bits,
                "group_size": group_size,
                "max_length": max_length,
                "eval_split": eval_split,
                "baseline_ppl": baseline_ppl,
            },
            "results": {name: {k: v for k, v in res.items()}
                       for name, res in sensitivity_results.items()},
            "ranking": [(name, res["sensitivity"]) for name, res in ranked],
        }
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(save_data, f, indent=2)
        print(f"\nResults saved to {save_path}")

    return sensitivity_results, baseline_ppl


def get_top_k_sensitive_layers(sensitivity_results, k, return_block_names=False):
    """
    Get the top-k most sensitive layers.

    If return_block_names=True, returns block-level identifiers like
    "layers.0." instead of full layer names. This is useful for the
    mixed-precision experiment where we want to skip ALL linear layers
    within a transformer block (not just one projection).

    Args:
        sensitivity_results: Output from profile_layer_sensitivity
        k: Number of layers (or blocks) to select
        return_block_names: If True, aggregate by block and return block prefixes

    Returns:
        selected: List of layer name patterns to skip during quantization
    """
    if return_block_names:
        # Aggregate sensitivity by transformer block
        block_sensitivity = {}
        for name, res in sensitivity_results.items():
            block_idx = res["block_idx"]
            if block_idx is not None:
                if block_idx not in block_sensitivity:
                    block_sensitivity[block_idx] = 0.0
                block_sensitivity[block_idx] += res["sensitivity"]

        # Sort blocks by total sensitivity
        ranked_blocks = sorted(block_sensitivity.items(),
                              key=lambda x: x[1], reverse=True)

        # Return top-k block name patterns
        selected = [f"layers.{block_idx}." for block_idx, _ in ranked_blocks[:k]]
        print(f"\nTop-{k} most sensitive transformer BLOCKS:")
        for block_idx, sens in ranked_blocks[:k]:
            print(f"  Block {block_idx}: total sensitivity = {sens:.4f}")

    else:
        # Return individual layer names
        ranked = sorted(sensitivity_results.items(),
                       key=lambda x: x[1]["sensitivity"], reverse=True)
        selected = [name for name, _ in ranked[:k]]
        print(f"\nTop-{k} most sensitive LAYERS:")
        for name, res in ranked[:k]:
            print(f"  {name}: sensitivity = {res['sensitivity']:.4f}")

    return selected


def get_random_layers(sensitivity_results, k, seed=123, return_block_names=False):
    """
    Get k RANDOM layers/blocks — this is our ablation control.

    If sensitivity-guided selection beats random selection at the same
    budget, it proves the sensitivity ranking contains useful information.
    This is a critical ablation for your paper.
    """
    import random
    random.seed(seed)

    if return_block_names:
        # Get unique block indices
        block_indices = set()
        for name, res in sensitivity_results.items():
            if res["block_idx"] is not None:
                block_indices.add(res["block_idx"])

        block_indices = list(block_indices)
        selected_blocks = random.sample(block_indices, min(k, len(block_indices)))
        selected = [f"layers.{idx}." for idx in selected_blocks]
        print(f"\nRandomly selected {k} blocks: {selected_blocks}")
    else:
        layer_names = list(sensitivity_results.keys())
        selected = random.sample(layer_names, min(k, len(layer_names)))
        print(f"\nRandomly selected {k} layers")

    return selected


def get_bottom_k_sensitive_layers(sensitivity_results, k, return_block_names=False):
    """
    Get the bottom-k LEAST sensitive layers/blocks.

    This is a critical ablation control. If protecting the LEAST sensitive blocks
    performs similarly to protecting the MOST sensitive ones, then the sensitivity
    ranking is not informative. If bottom-k performs poorly (close to uniform
    quantization), that validates that the ranking captures real structure.

    EXPECTED RESULT: bottom-k should perform close to uniform quantization,
    because protecting layers that don't need protection wastes the FP16 budget.
    """
    if return_block_names:
        block_sensitivity = {}
        for name, res in sensitivity_results.items():
            block_idx = res["block_idx"]
            if block_idx is not None:
                if block_idx not in block_sensitivity:
                    block_sensitivity[block_idx] = 0.0
                block_sensitivity[block_idx] += res["sensitivity"]

        # Sort ASCENDING — least sensitive first
        ranked_blocks = sorted(block_sensitivity.items(),
                              key=lambda x: x[1], reverse=False)

        selected = [f"layers.{block_idx}." for block_idx, _ in ranked_blocks[:k]]
        print(f"\nBottom-{k} LEAST sensitive transformer BLOCKS:")
        for block_idx, sens in ranked_blocks[:k]:
            print(f"  Block {block_idx}: total sensitivity = {sens:.4f}")

    else:
        ranked = sorted(sensitivity_results.items(),
                       key=lambda x: x[1]["sensitivity"], reverse=False)
        selected = [name for name, _ in ranked[:k]]
        print(f"\nBottom-{k} least sensitive LAYERS:")
        for name, res in ranked[:k]:
            print(f"  {name}: sensitivity = {res['sensitivity']:.4f}")

    return selected

def enforce_block_0(selected_blocks):
    """
    Prepend block 0 to a selection list if not already present.
    Returns the augmented list (size grows by 1 if block 0 was missing).
    
    Rationale: single-block sensitivity probes systematically undervalue
    the first transformer layer because errors in block 0 only manifest
    cumulatively through later blocks — a single-block perturbation
    isolated to block 0 doesn't trigger this effect. Prior work (SpQR,
    SqueezeLLM) consistently identifies first layers as critical, so we
    enforce block-0 protection as a structural prior.
    """
    block_0_pattern = "layers.0."
    if block_0_pattern in selected_blocks:
        return list(selected_blocks)
    return [block_0_pattern] + list(selected_blocks)


def get_top_k_with_block0(sensitivity_results, k, return_block_names=True):
    """Top-k by sensitivity, with block 0 enforced. Total size = k+1 (or k if block 0 was already in top-k)."""
    top_k = get_top_k_sensitive_layers(sensitivity_results, k=k, return_block_names=return_block_names)
    return enforce_block_0(top_k)


def get_random_with_block0(sensitivity_results, k, seed=42, return_block_names=True):
    """Random k blocks excluding block 0, with block 0 enforced. Total size = k+1."""
    import random
    random.seed(seed)
    block_indices = set()
    for name, res in sensitivity_results.items():
        if res["block_idx"] is not None and res["block_idx"] != 0:
            block_indices.add(res["block_idx"])
    block_indices = list(block_indices)
    selected_blocks = random.sample(block_indices, min(k, len(block_indices)))
    selected = ["layers.0."] + [f"layers.{idx}." for idx in selected_blocks]
    print(f"\nBlock-0-enforced + random {k}: {[0] + selected_blocks}")
    return selected
