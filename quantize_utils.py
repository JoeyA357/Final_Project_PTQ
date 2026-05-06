"""
quantize_utils.py — Round-To-Nearest (RTN) Quantization Utilities
=================================================================

This module implements the fundamental quantization operations:

Given a floating-point weight tensor W, uniform quantization maps each value
onto a b-bit integer grid using a scale factor s and zero-point z:

    Q(w) = clamp( round(w / s) + z,  0,  2^b - 1 )

The scale factor covers the full dynamic range:

    s = (max(W) - min(W)) / (2^b - 1)

The zero-point aligns the minimum value to 0:

    z = round(-min(W) / s)

Dequantization recovers an approximation of the original weight:

    W_hat = s * (Q(W) - z)

The quantization error is:  W - W_hat
"""

import torch
import torch.nn as nn


def quantize_tensor_rtn(weight: torch.Tensor, bits: int = 4, group_size: int = 128):
    """
    Apply Round-To-Nearest (RTN) quantization to a weight tensor.

    This is the simplest quantization scheme — no Hessian compensation (GPTQ),
    no activation-aware scaling (AWQ), no sparse isolation (SpQR). It serves as
    our baseline: if a method can't beat RTN, it's not doing anything useful.

    Args:
        weight: Float tensor of shape (out_features, in_features)
        bits: Target bit-width (e.g., 4 for INT4, 3 for INT3)
        group_size: Number of weights sharing one scale factor.
                    128 is the standard used by GPTQ, AWQ, SpQR papers.
                    -1 means per-channel (one scale per output row).

    Returns:
        quantized_weight: Dequantized float tensor (same shape as input)
                          This is W_hat = s * (Q(W) - z), back in float
                          for direct use in matrix multiplication.
        scale: Scale factors used
        zero_point: Zero points used

    Math being applied (per group):
        qmin = 0
        qmax = 2^bits - 1
        s = (max(group) - min(group)) / (qmax - qmin)
        z = round(-min(group) / s)
        Q(w) = clamp(round(w/s) + z, qmin, qmax)
        W_hat = s * (Q(w) - z)
    """
    assert weight.dim() == 2, "Expected 2D weight tensor (out_features, in_features)"

    out_features, in_features = weight.shape
    qmin = 0
    qmax = 2 ** bits - 1

    # If group_size is -1, treat each entire row as one group (per-channel)
    if group_size == -1:
        group_size = in_features

    # Pad if in_features is not divisible by group_size
    # (this happens in practice; we pad with zeros and trim after)
    if in_features % group_size != 0:
        pad_len = group_size - (in_features % group_size)
        weight_padded = torch.nn.functional.pad(weight, (0, pad_len), value=0)
    else:
        pad_len = 0
        weight_padded = weight

    # Reshape into groups: (out_features, num_groups, group_size)
    num_groups = weight_padded.shape[1] // group_size
    w_grouped = weight_padded.reshape(out_features, num_groups, group_size)

    # Compute per-group min and max
    w_min = w_grouped.min(dim=2, keepdim=True).values  # (out, num_groups, 1)
    w_max = w_grouped.max(dim=2, keepdim=True).values

    # Scale factor: s = (max - min) / (2^b - 1)
    # Add small epsilon to avoid division by zero for constant groups
    scale = (w_max - w_min) / (qmax - qmin)
    scale = torch.clamp(scale, min=1e-10)

    # Zero point: z = round(-min / s), clamped to [qmin, qmax]
    zero_point = torch.clamp(torch.round(-w_min / scale), qmin, qmax)

    # Quantize: Q(w) = clamp(round(w/s) + z, 0, 2^b - 1)
    w_quantized = torch.clamp(
        torch.round(w_grouped / scale) + zero_point,
        qmin, qmax
    )

    # Dequantize: W_hat = s * (Q(w) - z)
    w_dequantized = scale * (w_quantized - zero_point)

    # Reshape back and trim padding
    w_dequantized = w_dequantized.reshape(out_features, -1)
    if pad_len > 0:
        w_dequantized = w_dequantized[:, :in_features]

    # Also reshape scale and zero_point for reference
    scale = scale.squeeze(-1)          # (out_features, num_groups)
    zero_point = zero_point.squeeze(-1)

    return w_dequantized, scale, zero_point


def quantize_linear_layer(layer: nn.Linear, bits: int = 4, group_size: int = 128):
    """
    Quantize a single nn.Linear layer in-place using RTN.

    This modifies the layer's weight data directly. The layer remains a
    standard nn.Linear (no custom kernel needed), but its weights are now
    the dequantized approximation W_hat.

    In a real deployment, you'd store the integer weights + scales and use
    specialized kernels. For our sensitivity study, storing W_hat in float
    is sufficient because we only care about the ACCURACY impact, not
    inference speed.
    """
    with torch.no_grad():
        device = layer.weight.device
        w_float = layer.weight.data.float()

        w_quantized, scale, zp = quantize_tensor_rtn(w_float, bits, group_size)

        layer.weight.data = w_quantized.to(device).to(layer.weight.dtype)

    return scale, zp


def quantize_model_uniform(model, bits: int = 4, group_size: int = 128,
                           skip_layers: list = None):
    """
    Apply uniform RTN quantization to ALL linear layers in the model,
    optionally skipping specified layers (for mixed-precision experiments).

    Args:
        model: HuggingFace transformer model
        bits: Target bit-width
        group_size: Quantization group size
        skip_layers: List of layer name substrings to keep in FP16.
                     e.g., ["layers.0.", "layers.23."] keeps first and last
                     transformer layers in full precision.

    Returns:
        quantized_layer_names: List of layers that were quantized
        skipped_layer_names: List of layers that were kept in FP16
    """
    if skip_layers is None:
        skip_layers = []

    quantized_names = []
    skipped_names = []

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Check if this layer should be skipped
            should_skip = any(skip_str in name for skip_str in skip_layers)

            if should_skip:
                skipped_names.append(name)
            else:
                quantize_linear_layer(module, bits, group_size)
                quantized_names.append(name)

    return quantized_names, skipped_names


def compute_model_bits(model, bits_quantized: int, skip_layers: list = None):
    """
    Compute the average bits per parameter for a mixed-precision model.

    This is crucial for fair comparison: if you keep 4 layers in FP16 and
    quantize the rest to 3-bit, your average might be ~3.5 bits. You need
    to compare against a uniform method at the SAME average bit-width.

    Returns:
        avg_bits: Weighted average bits per parameter
        total_params: Total parameter count
        details: Dict with per-component breakdown
    """
    if skip_layers is None:
        skip_layers = []

    total_params = 0
    total_bits = 0
    details = {"fp16_params": 0, "quantized_params": 0}

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            n_params = module.weight.numel()
            should_skip = any(skip_str in name for skip_str in skip_layers)

            if should_skip:
                total_bits += n_params * 16
                details["fp16_params"] += n_params
            else:
                # Account for quantized weights + scale/zero-point overhead
                # Each group of group_size weights needs 1 scale (FP16) + 1 zero-point (INT8)
                # Overhead per weight ≈ (16 + 8) / group_size bits
                group_overhead = (16 + 8) / 128  # ~0.1875 bits per weight
                total_bits += n_params * (bits_quantized + group_overhead)
                details["quantized_params"] += n_params

            total_params += n_params

            # Include bias if present
            if module.bias is not None:
                bias_params = module.bias.numel()
                total_bits += bias_params * 16  # biases always FP16
                total_params += bias_params

    avg_bits = total_bits / total_params if total_params > 0 else 0
    details["total_params"] = total_params
    details["avg_bits"] = avg_bits

    return avg_bits, total_params, details


def compute_quantization_error(model, bits: int = 4, group_size: int = 128,
                                skip_layers: list = None):
    """
    Compute the per-layer quantization error WITHOUT modifying the model.

    For each linear layer, we compute:
        error = || W - W_hat ||_F / || W ||_F    (relative Frobenius norm)

    This is a proxy metric that measures how much the weights are numerically
    distorted by quantization. It's useful because:
    1. It doesn't require a forward pass (fast to compute)
    2. It correlates with (but doesn't equal) the output distortion
    3. It lets us visualize which layers have the most weight distortion

    WHY RELATIVE NORM?
    The absolute error || W - W_hat ||_F depends on the scale of the weights.
    Normalizing by || W ||_F makes layers comparable regardless of their magnitude.

    IMPORTANT DISTINCTION (for your presentation):
    This measures WEIGHT error, not OUTPUT error. A large weight error in a layer
    with small activations might not matter, while a small weight error in a layer
    with large activations could be devastating. This is exactly the insight behind
    AWQ (Lin et al., 2024): saliency = weight * activation, not just weight alone.

    Args:
        model: HuggingFace transformer model (NOT modified)
        bits: Bit-width to compute error for
        group_size: Quantization group size
        skip_layers: Layers to exclude (would be FP16, so error = 0)

    Returns:
        errors: OrderedDict mapping layer_name -> {
            "relative_error": float,  # || W - W_hat ||_F / || W ||_F
            "absolute_error": float,  # || W - W_hat ||_F
            "weight_norm": float,     # || W ||_F
            "max_error": float,       # max element-wise |W - W_hat|
            "num_params": int,
            "block_idx": int or None,
            "component": str
        }
    """
    from collections import OrderedDict

    if skip_layers is None:
        skip_layers = []

    errors = OrderedDict()

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            should_skip = any(skip_str in name for skip_str in skip_layers)

            if should_skip:
                continue

            with torch.no_grad():
                w_orig = module.weight.data.float()
                w_quantized, _, _ = quantize_tensor_rtn(w_orig, bits, group_size)

                diff = w_orig - w_quantized
                abs_error = torch.norm(diff).item()
                w_norm = torch.norm(w_orig).item()
                rel_error = abs_error / w_norm if w_norm > 0 else 0.0
                max_error = diff.abs().max().item()

            # Parse block index
            block_idx = None
            parts = name.split(".")
            for j, part in enumerate(parts):
                if part == "layers" and j + 1 < len(parts):
                    try:
                        block_idx = int(parts[j + 1])
                    except ValueError:
                        pass

            errors[name] = {
                "relative_error": rel_error,
                "absolute_error": abs_error,
                "weight_norm": w_norm,
                "max_error": max_error,
                "num_params": module.weight.numel(),
                "block_idx": block_idx,
                "component": name.split(".")[-1],
            }

    return errors
