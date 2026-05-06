"""
analyze_results.py — Generate Tables, Plots, and Comparison with Literature
============================================================================

USAGE:
    python analyze_results.py --results_dir results --model opt-125m
"""

import json
import os
import argparse
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# ============================================================================
# PUBLISHED REFERENCE NUMBERS (verified from GPTQ paper, Frantar et al. 2023)
# ============================================================================
# All values are per-channel (no grouping). Our g128 RTN should be BETTER
# than their per-channel RTN because grouping constrains outlier damage.

REFERENCE_NUMBERS = {
    "opt-125m": {
        "wikitext2": {"FP16": 27.66, "GPTQ_W4": 31.12, "GPTQ_W3": 53.85,
                      "RTN_W4": 37.28, "RTN_W3": 1.3e3},
        "ptb":       {"FP16": 32.55, "GPTQ_W4": 36.96, "GPTQ_W3": 65.18,
                      "RTN_W4": 45.01, "RTN_W3": 1.2e3},
        "c4":        {"FP16": 24.60, "GPTQ_W4": 26.97, "GPTQ_W3": 39.05,
                      "RTN_W4": 31.62, "RTN_W3": 731},
    },
    "opt-350m": {
        "wikitext2": {"FP16": 22.01, "GPTQ_W4": 24.24, "GPTQ_W3": 33.79,
                      "RTN_W4": 25.95, "RTN_W3": 64.57},
        "ptb":       {"FP16": 26.08, "GPTQ_W4": 28.85, "GPTQ_W3": 39.48,
                      "RTN_W4": 31.12, "RTN_W3": 81.07},
        "c4":        {"FP16": 20.71, "GPTQ_W4": 22.61, "GPTQ_W3": 28.34,
                      "RTN_W4": 23.93, "RTN_W3": 49.82},
    },
}


# ============================================================================
# HELPERS for the new B0-enforced label scheme
# ============================================================================

def is_b0_enforced(label):
    """Detect block-0-enforced variants by their `_plus_B0` suffix."""
    return "_plus_B0" in label


def parse_k_from_label(label, prefix):
    """
    Robustly parse k from labels like:
        ..._protect_top1, ..._protect_top1_plus_B0,
        ..._protect_random4, ..._protect_random4_plus_B0,
        ..._protect_bottom2
    Returns the integer k.
    """
    # Match `prefix` followed by one or more digits, with anything after
    m = re.search(rf"{prefix}(\d+)", label)
    if m is None:
        return None
    return int(m.group(1))


def load_results(results_dir, model_short):
    """Load all result files."""
    data = {}
    for fname, key in [
        (f"{model_short}_all_results.json", "results"),
        (f"{model_short}_sensitivity_W4.json", "sensitivity"),
        (f"{model_short}_quant_errors.json", "errors"),
    ]:
        path = os.path.join(results_dir, fname)
        if os.path.exists(path):
            with open(path) as f:
                data[key] = json.load(f)
        else:
            print(f"  Not found: {path}")
            data[key] = None
    return data


# ============================================================================
# 1. MULTI-DATASET COMPARISON TABLE
# ============================================================================

def generate_comparison_table(results, model_short, output_dir):
    """Print and save a multi-dataset comparison table."""
    ref = REFERENCE_NUMBERS.get(model_short, {})

    lines = []
    header = (f"{'Method':<45} {'Bits':>6} "
              f"{'Wiki2':>8} {'PTB':>8} {'C4':>8} {'Source'}")
    sep = "-" * 95

    lines.append("=" * 95)
    lines.append(f"COMPARISON TABLE — {model_short.upper()}")
    lines.append("=" * 95)
    lines.append(header)
    lines.append(sep)

    ref_wiki = ref.get("wikitext2", {})
    ref_ptb = ref.get("ptb", {})
    ref_c4 = ref.get("c4", {})

    lines.append(f"{'FP16 (GPTQ paper)':<45} {'16.00':>6} "
                 f"{ref_wiki.get('FP16', ''):>8} {ref_ptb.get('FP16', ''):>8} "
                 f"{ref_c4.get('FP16', ''):>8} {'Frantar23 Tab10-12'}")

    lines.append(f"{'GPTQ W4 per-ch (paper)':<45} {'4.00':>6} "
                 f"{ref_wiki.get('GPTQ_W4', ''):>8} {ref_ptb.get('GPTQ_W4', ''):>8} "
                 f"{ref_c4.get('GPTQ_W4', ''):>8} {'Frantar23 Tab10-12'}")

    lines.append(f"{'GPTQ W3 per-ch (paper)':<45} {'3.00':>6} "
                 f"{ref_wiki.get('GPTQ_W3', ''):>8} {ref_ptb.get('GPTQ_W3', ''):>8} "
                 f"{ref_c4.get('GPTQ_W3', ''):>8} {'Frantar23 Tab10-12'}")

    lines.append(f"{'RTN W4 per-ch (paper)':<45} {'4.00':>6} "
                 f"{ref_wiki.get('RTN_W4', ''):>8} {ref_ptb.get('RTN_W4', ''):>8} "
                 f"{ref_c4.get('RTN_W4', ''):>8} {'Frantar23 Tab10-12'}")

    lines.append(sep)
    lines.append(">>> OUR RESULTS <<<")
    lines.append(sep)

    for r in results["results"]:
        wiki = r["ppl"].get("wikitext2", {}).get("perplexity", "—")
        ptb_v = r["ppl"].get("ptb", {}).get("perplexity", "—")
        c4_v = r["ppl"].get("c4", {}).get("perplexity", "—")
        fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else str(v)

        # Distinct markers, with B0-enforced variants flagged separately
        b0 = is_b0_enforced(r["label"])
        if "protect_top" in r["label"]:
            marker = " *** (B0)" if b0 else " ***"
        elif "protect_bottom" in r["label"]:
            marker = " (bottom-k ctrl, B0)" if b0 else " (bottom-k ctrl)"
        elif "protect_random" in r["label"]:
            marker = " (random ctrl, B0)" if b0 else " (random ctrl)"
        else:
            marker = ""

        lines.append(f"{r['label']:<45} {r['avg_bits']:>6.2f} "
                     f"{fmt(wiki):>8} {fmt(ptb_v):>8} {fmt(c4_v):>8}{marker}")

    lines.append("=" * 95)

    text = "\n".join(lines)
    print(text)

    path = os.path.join(output_dir, f"{model_short}_comparison_table.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\nTable saved to {path}")


# ============================================================================
# 1b. NEW: BLOCK-0 ENFORCEMENT MATCHED-BUDGET TABLE
# ============================================================================

def generate_block0_table(results, model_short, output_dir):
    """
    Focused table: matched-budget comparisons that isolate the effect of
    block-0 enforcement.

    For each total-protection size T in {2, 4}, compare:
        top-T            (T blocks chosen by sensitivity)
        top-(T-1)+B0     (block 0 enforced, remaining T-1 by sensitivity)
        random-T         (T random blocks)
        random-(T-1)+B0  (block 0 enforced, remaining T-1 random)

    These rows all consume the same FP16 budget, so any perplexity
    difference is attributable to the selection strategy.
    """
    if results is None:
        return

    # Build a lookup: label → row
    by_label = {r["label"]: r for r in results["results"]}

    def find(pattern):
        for label, row in by_label.items():
            if pattern in label:
                return row
        return None

    lines = []
    lines.append("=" * 95)
    lines.append(f"BLOCK-0 ENFORCEMENT — MATCHED-BUDGET COMPARISON — {model_short.upper()}")
    lines.append("=" * 95)
    lines.append(f"{'Selection strategy':<35} {'Total protected':>18} "
                 f"{'Bits':>6} {'Wiki2':>8} {'PTB':>8} {'C4':>8}")
    lines.append("-" * 95)

    # Pairs of (label_substring, display_name, total_protected)
    rows = [
        ("MIXED_W3_protect_top2",            "top-2 (sensitivity-only)",       2),
        ("MIXED_W3_protect_top1_plus_B0",    "top-1 + B0 enforced",            2),
        ("MIXED_W3_protect_random2",         "random-2",                       2),
        ("MIXED_W3_protect_random1_plus_B0", "random-1 + B0 enforced",         2),
        ("",                                  "",                                None),  # spacer
        ("MIXED_W3_protect_top4",            "top-4 (sensitivity-only)",       4),
        ("MIXED_W3_protect_top3_plus_B0",    "top-3 + B0 enforced",            4),
        ("MIXED_W3_protect_random4",         "random-4",                       4),
        ("MIXED_W3_protect_random3_plus_B0", "random-3 + B0 enforced",         4),
    ]

    for pattern, display, total in rows:
        if pattern == "":
            lines.append("-" * 95)
            continue

        row = find(pattern)
        if row is None:
            lines.append(f"{display:<35} {str(total):>18} "
                         f"{'—':>6} {'—':>8} {'—':>8} {'—':>8}")
            continue

        wiki = row["ppl"].get("wikitext2", {}).get("perplexity", "—")
        ptb_v = row["ppl"].get("ptb", {}).get("perplexity", "—")
        c4_v = row["ppl"].get("c4", {}).get("perplexity", "—")
        fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else str(v)

        lines.append(f"{display:<35} {str(total):>18} "
                     f"{row['avg_bits']:>6.2f} "
                     f"{fmt(wiki):>8} {fmt(ptb_v):>8} {fmt(c4_v):>8}")

    lines.append("=" * 95)
    lines.append("INTERPRETATION:")
    lines.append("  - top-(T-1)+B0 vs top-T: does enforcing block-0 outperform pure ranking?")
    lines.append("  - random-(T-1)+B0 vs top-(T-1)+B0: does the ranking still help once B0 is fixed?")
    lines.append("=" * 95)

    text = "\n".join(lines)
    print(text)

    path = os.path.join(output_dir, f"{model_short}_block0_table.txt")
    with open(path, "w") as f:
        f.write(text)
    print(f"\nBlock-0 table saved to {path}")


# ============================================================================
# 2. PER-BLOCK SENSITIVITY BAR CHART
# ============================================================================

def plot_block_sensitivity_bars(sensitivity, model_short, output_dir):
    """
    Bar chart showing per-block sensitivity (aggregated across all layers
    within each transformer block). This is the core finding visualization.
    """
    if sensitivity is None:
        return

    results = sensitivity["results"]

    # Aggregate by block
    block_sens = {}
    for name, res in results.items():
        idx = res["block_idx"]
        if idx is not None:
            if idx not in block_sens:
                block_sens[idx] = 0.0
            block_sens[idx] += res["sensitivity"]

    blocks = sorted(block_sens.keys())
    values = [block_sens[b] for b in blocks]

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#d32f2f" if v == max(values) else
              "#ff7043" if v > np.median(values) else "#42a5f5"
              for v in values]
    bars = ax.bar(range(len(blocks)), values, color=colors, edgecolor="white", linewidth=0.5)

    ax.set_xlabel("Transformer Block Index", fontsize=12)
    ax.set_ylabel("Sensitivity (ΔPerplexity)", fontsize=12)
    ax.set_title(f"Per-Block Quantization Sensitivity — {model_short}\n"
                 f"(W4 RTN, higher = more damage when quantized)", fontsize=13)
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels([str(b) for b in blocks])
    ax.grid(True, alpha=0.3, axis="y")

    # Annotate the most sensitive block
    max_idx = values.index(max(values))
    ax.annotate(f"Block {blocks[max_idx]}\nΔPPL={values[max_idx]:.2f}",
               xy=(max_idx, values[max_idx]),
               xytext=(max_idx + 1, values[max_idx] * 0.9),
               arrowprops=dict(arrowstyle="->", color="black"),
               fontsize=9, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_block_sensitivity_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Block sensitivity bars saved to {path}")


# ============================================================================
# 3. SENSITIVITY HEATMAP (block × component)
# ============================================================================

def plot_sensitivity_heatmap(sensitivity, model_short, output_dir):
    """Heatmap: block index vs component (q_proj, k_proj, v_proj, etc.)."""
    if sensitivity is None:
        return

    results = sensitivity["results"]
    blocks = {}
    components_set = set()

    for name, res in results.items():
        idx = res["block_idx"]
        comp = res["component"]
        if idx is not None:
            components_set.add(comp)
            if idx not in blocks:
                blocks[idx] = {}
            blocks[idx][comp] = res["sensitivity"]

    block_indices = sorted(blocks.keys())
    components = sorted(components_set)

    matrix = np.zeros((len(block_indices), len(components)))
    for i, idx in enumerate(block_indices):
        for j, comp in enumerate(components):
            matrix[i, j] = blocks[idx].get(comp, 0)

    fig, ax = plt.subplots(figsize=(10, max(6, len(block_indices) * 0.4)))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(components)))
    ax.set_xticklabels(components, rotation=45, ha="right")
    ax.set_yticks(range(len(block_indices)))
    ax.set_yticklabels([f"Block {idx}" for idx in block_indices])
    ax.set_title(f"Sensitivity Heatmap — {model_short} (W4 RTN)")

    for i in range(len(block_indices)):
        for j in range(len(components)):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=color, fontsize=8)

    plt.colorbar(im, label="ΔPerplexity")
    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_sensitivity_heatmap.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Sensitivity heatmap saved to {path}")


# ============================================================================
# 4. PPL vs BITS (Pareto plot) — distinct markers for B0-enforced points
# ============================================================================

def plot_ppl_vs_bits(results, model_short, output_dir):
    """Perplexity vs average bits — shows if mixed-precision is Pareto-better."""
    if results is None:
        return

    ref = REFERENCE_NUMBERS.get(model_short, {}).get("wikitext2", {})

    fig, ax = plt.subplots(figsize=(10, 7))

    uniform_bits, uniform_ppls = [], []
    mixed_top_bits, mixed_top_ppls, mixed_top_labels = [], [], []
    mixed_top_b0_bits, mixed_top_b0_ppls, mixed_top_b0_labels = [], [], []
    mixed_rand_bits, mixed_rand_ppls = [], []
    mixed_rand_b0_bits, mixed_rand_b0_ppls = [], []
    mixed_bottom_bits, mixed_bottom_ppls = [], []

    for r in results["results"]:
        ppl = r["ppl"].get("wikitext2", {}).get("perplexity")
        if ppl is None:
            continue

        b0 = is_b0_enforced(r["label"])

        if "FP16" in r["label"]:
            ax.scatter(r["avg_bits"], ppl, s=150, c="green", marker="*",
                      zorder=5, label="FP16 baseline")
        elif "RTN_W" in r["label"] and "MIXED" not in r["label"] and "g64" not in r["label"]:
            uniform_bits.append(r["avg_bits"])
            uniform_ppls.append(ppl)
        elif "protect_top" in r["label"]:
            short = r["label"].split("_protect_")[-1]
            if b0:
                mixed_top_b0_bits.append(r["avg_bits"])
                mixed_top_b0_ppls.append(ppl)
                mixed_top_b0_labels.append(short)
            else:
                mixed_top_bits.append(r["avg_bits"])
                mixed_top_ppls.append(ppl)
                mixed_top_labels.append(short)
        elif "protect_random" in r["label"]:
            if b0:
                mixed_rand_b0_bits.append(r["avg_bits"])
                mixed_rand_b0_ppls.append(ppl)
            else:
                mixed_rand_bits.append(r["avg_bits"])
                mixed_rand_ppls.append(ppl)
        elif "protect_bottom" in r["label"]:
            mixed_bottom_bits.append(r["avg_bits"])
            mixed_bottom_ppls.append(ppl)

    if uniform_bits:
        ax.plot(uniform_bits, uniform_ppls, "bo-", markersize=8, linewidth=2,
                label="Uniform RTN g128", zorder=3)
        for b, p in zip(uniform_bits, uniform_ppls):
            ax.annotate(f"W{int(round(b))}", (b, p), textcoords="offset points",
                       xytext=(10, 5), fontsize=9)

    if mixed_top_bits:
        ax.scatter(mixed_top_bits, mixed_top_ppls, s=100, c="red",
                  marker="D", zorder=4, label="Sensitivity-guided top-k")
        for b, p, l in zip(mixed_top_bits, mixed_top_ppls, mixed_top_labels):
            ax.annotate(l, (b, p), textcoords="offset points",
                       xytext=(10, -10), fontsize=8, color="red")

    if mixed_top_b0_bits:
        ax.scatter(mixed_top_b0_bits, mixed_top_b0_ppls, s=120, c="darkred",
                  marker="s", zorder=5, edgecolor="black", linewidth=1.2,
                  label="Sensitivity-guided + B0 enforced (ours)")
        for b, p, l in zip(mixed_top_b0_bits, mixed_top_b0_ppls, mixed_top_b0_labels):
            ax.annotate(l, (b, p), textcoords="offset points",
                       xytext=(10, 8), fontsize=8, color="darkred",
                       fontweight="bold")

    if mixed_rand_bits:
        ax.scatter(mixed_rand_bits, mixed_rand_ppls, s=80, c="gray",
                  marker="x", zorder=3, label="Random-block control")

    if mixed_rand_b0_bits:
        ax.scatter(mixed_rand_b0_bits, mixed_rand_b0_ppls, s=80, c="black",
                  marker="P", zorder=3, label="Random + B0 enforced (control)")

    if mixed_bottom_bits:
        ax.scatter(mixed_bottom_bits, mixed_bottom_ppls, s=80, c="orange",
                  marker="s", zorder=3, label="Bottom-k control")

    # Reference points from GPTQ paper
    if ref:
        if "GPTQ_W4" in ref:
            ax.scatter(4, ref["GPTQ_W4"], s=120, c="purple", marker="^",
                      zorder=5, label="GPTQ W4 per-ch (paper)")
        if "GPTQ_W3" in ref:
            ax.scatter(3, ref["GPTQ_W3"], s=120, c="purple", marker="v", zorder=5)
            ax.annotate("GPTQ W3", (3, ref["GPTQ_W3"]),
                       textcoords="offset points", xytext=(-30, 10),
                       fontsize=9, color="purple")
        if "RTN_W4" in ref:
            ax.scatter(4, ref["RTN_W4"], s=100, c="orange", marker="s",
                      zorder=5, label="RTN W4 per-ch (paper)")

    ax.set_xlabel("Average Bits per Parameter", fontsize=12)
    ax.set_ylabel("WikiText-2 Perplexity", fontsize=12)
    ax.set_title(f"Perplexity vs. Compression — {model_short}\n(Lower-left is better)",
                 fontsize=13)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    all_ppls = [r["ppl"].get("wikitext2", {}).get("perplexity", 0)
                for r in results["results"]
                if r["ppl"].get("wikitext2", {}).get("perplexity") is not None]
    if all_ppls:
        ax.set_ylim(bottom=0, top=min(max(all_ppls) * 1.1, 200))

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_ppl_vs_bits.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"PPL vs bits plot saved to {path}")


# ============================================================================
# 5. ABLATION: top-k vs random-k vs bottom-k (original — B0 variants excluded)
# ============================================================================

def plot_ablation(results, model_short, output_dir):
    """
    Bar chart comparing guided vs random vs bottom-k at each k.
    NOTE: B0-enforced variants are excluded here and shown in a separate figure
    (plot_block0_enforcement) to keep this plot's interpretation unchanged.
    """
    if results is None:
        return

    guided, random_ctrl, bottom_ctrl = {}, {}, {}

    for r in results["results"]:
        # Skip B0-enforced rows in this figure — they have their own plot
        if is_b0_enforced(r["label"]):
            continue

        ppl = r["ppl"].get("wikitext2", {}).get("perplexity")
        if ppl is None:
            continue
        if "MIXED_W3" in r["label"]:
            if "protect_top" in r["label"]:
                k = parse_k_from_label(r["label"], "top")
                if k is not None:
                    guided[k] = ppl
            elif "protect_random" in r["label"]:
                k = parse_k_from_label(r["label"], "random")
                if k is not None:
                    random_ctrl[k] = ppl
            elif "protect_bottom" in r["label"]:
                k = parse_k_from_label(r["label"], "bottom")
                if k is not None:
                    bottom_ctrl[k] = ppl

    if not guided:
        print("No mixed-precision W3 results for ablation")
        return

    # Uniform W3 baseline
    uniform_w3 = next(
        (r["ppl"]["wikitext2"]["perplexity"] for r in results["results"]
         if "RTN_W3" in r["label"] and "MIXED" not in r["label"]
         and r["ppl"].get("wikitext2", {}).get("perplexity") is not None),
        None
    )

    ks = sorted(guided.keys())
    x = np.arange(len(ks))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars_g = ax.bar(x - width, [guided[k] for k in ks], width,
                    label="Sensitivity-guided (top-k)", color="#d32f2f", alpha=0.85)

    if any(k in random_ctrl for k in ks):
        bars_r = ax.bar(x, [random_ctrl.get(k, 0) for k in ks], width,
                        label="Random-k control", color="#9e9e9e", alpha=0.85)

    if any(k in bottom_ctrl for k in ks):
        bottom_vals = []
        bottom_xs = []
        for i, k in enumerate(ks):
            if k in bottom_ctrl:
                bottom_vals.append(bottom_ctrl[k])
                bottom_xs.append(x[i] + width)
        if bottom_vals:
            ax.bar(bottom_xs, bottom_vals, width,
                   label="Bottom-k control", color="#ff9800", alpha=0.85)

    if uniform_w3:
        ax.axhline(y=uniform_w3, color="blue", linestyle="--", linewidth=2,
                   label=f"Uniform RTN W3 ({uniform_w3:.1f})")

    ax.set_xlabel("Number of Protected Blocks (k)", fontsize=12)
    ax.set_ylabel("WikiText-2 Perplexity", fontsize=12)
    ax.set_title(f"Ablation: Block Selection Strategy — {model_short}\n"
                 f"(Base: W3 RTN, protected blocks in FP16)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_ablation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Ablation plot saved to {path}")


# ============================================================================
# 5b. NEW: BLOCK-0 ENFORCEMENT MATCHED-BUDGET ABLATION
# ============================================================================

def plot_block0_enforcement(results, model_short, output_dir):
    """
    For each total-protection size T (=2 and =4), render four matched-budget
    bars side-by-side:
        top-T            (sensitivity ranks all T)
        top-(T-1)+B0     (block 0 forced, sensitivity ranks the remaining T-1)
        random-T         (T random)
        random-(T-1)+B0  (block 0 forced, random for the remaining T-1)

    These four configurations all consume identical FP16 budget at each T,
    so the bars isolate the effect of (a) block-0 enforcement and (b) the
    residual value of the sensitivity ranking once block 0 is fixed.
    """
    if results is None:
        return

    by_label = {r["label"]: r for r in results["results"]}

    def get_ppl(pattern):
        for label, row in by_label.items():
            if pattern in label:
                ppl = row["ppl"].get("wikitext2", {}).get("perplexity")
                if ppl is not None:
                    return ppl, row["avg_bits"]
        return None, None

    # Total protection sizes we want to compare. Match each T to the four strategies.
    total_sizes = [2, 4]
    strategies = [
        ("Top-T (sensitivity)",   "MIXED_W3_protect_top{T}",            "#d32f2f"),
        ("Top-(T-1) + B0",        "MIXED_W3_protect_top{Tm1}_plus_B0",  "#7b1fa2"),
        ("Random-T",              "MIXED_W3_protect_random{T}",         "#9e9e9e"),
        ("Random-(T-1) + B0",     "MIXED_W3_protect_random{Tm1}_plus_B0", "#5d4037"),
    ]

    # Collect data
    bar_data = {strat[0]: [] for strat in strategies}
    bits_data = {strat[0]: [] for strat in strategies}
    for T in total_sizes:
        for display, pattern_template, _ in strategies:
            pattern = pattern_template.format(T=T, Tm1=T - 1)
            ppl, bits = get_ppl(pattern)
            bar_data[display].append(ppl)
            bits_data[display].append(bits)

    # Skip if we have no B0-enforced data at all
    has_b0 = any(any(v is not None for v in bar_data[s[0]])
                 for s in strategies if "B0" in s[0])
    if not has_b0:
        print("No B0-enforced results found — skipping plot_block0_enforcement")
        return

    # Uniform W3 baseline
    uniform_w3 = next(
        (r["ppl"]["wikitext2"]["perplexity"] for r in results["results"]
         if "RTN_W3" in r["label"] and "MIXED" not in r["label"]
         and r["ppl"].get("wikitext2", {}).get("perplexity") is not None),
        None
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    n_groups = len(total_sizes)
    n_strats = len(strategies)
    x = np.arange(n_groups)
    width = 0.18

    for i, (display, _, color) in enumerate(strategies):
        vals = bar_data[display]
        # Replace None with 0 for plotting; we'll skip those bars
        plot_vals = [v if v is not None else 0 for v in vals]
        offsets = (i - (n_strats - 1) / 2) * width
        bars = ax.bar(x + offsets, plot_vals, width,
                      label=display, color=color, alpha=0.85)
        # Annotate values on each bar; mark missing data
        for j, (bar, val) in enumerate(zip(bars, vals)):
            if val is None:
                ax.text(bar.get_x() + bar.get_width() / 2, 1, "N/A",
                        ha="center", va="bottom", fontsize=8, color="red")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    if uniform_w3:
        ax.axhline(y=uniform_w3, color="blue", linestyle="--", linewidth=2,
                   label=f"Uniform RTN W3 ({uniform_w3:.1f})")

    ax.set_xlabel("Total Protected Blocks (T)", fontsize=12)
    ax.set_ylabel("WikiText-2 Perplexity", fontsize=12)
    ax.set_title(f"Block-0 Enforcement vs. Sensitivity-Only Selection — {model_short}\n"
                 f"(All four bars within a group use identical FP16 budget)",
                 fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels([f"T={T}" for T in total_sizes])
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_block0_enforcement.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Block-0 enforcement plot saved to {path}")


# ============================================================================
# 6. QUANTIZATION ERROR NORMS
# ============================================================================

def plot_error_norms(errors, sensitivity, model_short, output_dir):
    """
    Plot per-layer quantization error norms alongside sensitivity scores.
    Shows whether weight-space error correlates with output-space damage.
    """
    if errors is None:
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax_idx, (bits_key, ax) in enumerate(zip(["W4_g128", "W3_g128"], axes)):
        if bits_key not in errors:
            continue

        err_data = errors[bits_key]
        names = list(err_data.keys())

        block_indices = []
        rel_errors = []
        components = []
        for name in names:
            info = err_data[name]
            if info["block_idx"] is not None:
                block_indices.append(info["block_idx"])
                rel_errors.append(info["relative_error"])
                components.append(info["component"])

        comp_colors = {
            "q_proj": "#1976d2", "k_proj": "#2196f3",
            "v_proj": "#d32f2f", "out_proj": "#f44336",
            "fc1": "#4caf50", "fc2": "#81c784",
        }
        colors = [comp_colors.get(c, "#9e9e9e") for c in components]

        ax.scatter(block_indices, rel_errors, c=colors, s=40, alpha=0.8)
        ax.set_xlabel("Transformer Block Index")
        ax.set_ylabel("Relative Error (‖W-Ŵ‖/‖W‖)")
        ax.set_title(f"{bits_key} Quantization Error — {model_short}")
        ax.grid(True, alpha=0.3)

        for comp, color in comp_colors.items():
            ax.scatter([], [], c=color, s=40, label=comp)
        ax.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_error_norms.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Error norms plot saved to {path}")


# ============================================================================
# 7. ERROR vs SENSITIVITY CORRELATION
# ============================================================================

def plot_error_vs_sensitivity(errors, sensitivity, model_short, output_dir):
    """
    Scatter plot: weight-space error vs output-space sensitivity.
    If correlated: weight norms are a cheap proxy for sensitivity.
    If not: output-based profiling (our method) captures something weight norms miss.
    """
    if errors is None or sensitivity is None:
        return

    err_data = errors.get("W4_g128", {})
    sens_data = sensitivity["results"]

    matched_err = []
    matched_sens = []
    labels = []

    for name in err_data:
        if name in sens_data:
            matched_err.append(err_data[name]["relative_error"])
            matched_sens.append(sens_data[name]["sensitivity"])
            labels.append(err_data[name]["component"])

    if not matched_err:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    comp_colors = {
        "q_proj": "#1976d2", "k_proj": "#2196f3",
        "v_proj": "#d32f2f", "out_proj": "#f44336",
        "fc1": "#4caf50", "fc2": "#81c784",
    }
    colors = [comp_colors.get(l, "#9e9e9e") for l in labels]

    ax.scatter(matched_err, matched_sens, c=colors, s=50, alpha=0.7)
    ax.set_xlabel("Relative Weight Error (‖W-Ŵ‖/‖W‖)", fontsize=11)
    ax.set_ylabel("Sensitivity (ΔPerplexity)", fontsize=11)
    ax.set_title(f"Weight Error vs. Output Sensitivity — {model_short}\n"
                 f"(Correlation validates/invalidates weight norms as proxy)",
                 fontsize=12)
    ax.grid(True, alpha=0.3)

    corr = np.corrcoef(matched_err, matched_sens)[0, 1]
    ax.text(0.05, 0.95, f"Pearson r = {corr:.3f}",
            transform=ax.transAxes, fontsize=11, verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    for comp, color in comp_colors.items():
        ax.scatter([], [], c=color, s=50, label=comp)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    path = os.path.join(output_dir, f"{model_short}_error_vs_sensitivity.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Error vs sensitivity plot saved to {path} (r={corr:.3f})")


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--model", type=str, default="opt-125m")
    args = parser.parse_args()

    data = load_results(args.results_dir, args.model)

    if data["results"]:
        generate_comparison_table(data["results"], args.model, args.results_dir)
        generate_block0_table(data["results"], args.model, args.results_dir)  # NEW
        plot_ppl_vs_bits(data["results"], args.model, args.results_dir)
        plot_ablation(data["results"], args.model, args.results_dir)
        plot_block0_enforcement(data["results"], args.model, args.results_dir)  # NEW

    if data["sensitivity"]:
        plot_block_sensitivity_bars(data["sensitivity"], args.model, args.results_dir)
        plot_sensitivity_heatmap(data["sensitivity"], args.model, args.results_dir)

    if data["errors"]:
        plot_error_norms(data["errors"], data["sensitivity"], args.model, args.results_dir)

    if data["errors"] and data["sensitivity"]:
        plot_error_vs_sensitivity(data["errors"], data["sensitivity"],
                                  args.model, args.results_dir)

    print("\nAll analysis complete. Check the results directory for outputs.")


if __name__ == "__main__":
    main()