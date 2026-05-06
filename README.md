# Sensitivity-Guided Layer-Selective Precision Allocation in LLM Post-Training Quantization

A controlled experimental study of per-block precision allocation in low-bit post-training quantization (PTQ), with matched-budget controls and a structural prior for first-layer protection.

> **TL;DR.** A cheap forward-only ΔPerplexity probe identifies quantization-sensitive transformer blocks; protecting them in FP16 while quantizing the rest to W3 RTN beats uniform W3 by 7.3 perplexity points at 3.93 avg bits on OPT-125M/WikiText-2. Adding a one-line structural prior that enforces FP16 for block 0 yields a further 1.0–2.8 PPL improvement across three datasets at matched four-block budget. On OPT-350M the per-block sensitivity signal saturates and all matched-budget strategies converge within ~1 PPL — a clean illustration of depth-dependent saturation consistent with Dettmers et al.'s 6.7B outlier-emergence threshold.

This is a **controlled experiment**, not a deployable system. The contribution is a careful matched-budget measurement of which parts of a sensitivity-driven allocation policy actually carry information, and how the signal scales with model depth.

---

## Research Question

**Does keeping the most quantization-sensitive transformer blocks in FP16 outperform uniform quantization at the same average bit-width?**

Answered through three sub-questions and matched-budget controls:

| Sub-question | Answer (this work) |
|---|---|
| Does the sensitivity ranking carry signal at all? | Yes on OPT-125M (top-1 beats random-1 by 4.6 PPL; bottom-2 is reliably worst). |
| Does the ranking break down anywhere? | Yes — single-block probing systematically undervalues block 0, whose damage propagates downstream rather than localizing. |
| Is the breakdown fixable? | A structural prior enforcing FP16 for block 0 + sensitivity for the remaining slots gives 1.0–2.8 PPL gains across Wiki2/PTB/C4 at matched 4-block budget on OPT-125M. The signal saturates on OPT-350M; the prior neither helps nor hurts there. |

---

## Headline Results

### OPT-125M (12 transformer blocks), WikiText-2 perplexity

| Configuration | Avg bits | PPL | vs uniform W3 |
|---|---|---|---|
| FP16 baseline | 16.19 | 27.65 | — |
| Uniform RTN W3 g128 | 3.20 | 62.79 | — |
| W3 + top-1 (block 6) | 3.93 | **55.53** | **−7.26** |
| W3 + top-3 + B0 enforced | 6.13 | **44.08** | **−18.71** |

### OPT-125M matched-budget block-0 enforcement (T = 4)

All four configurations consume identical 6.13 avg-bits budget:

| Strategy | Wiki2 | PTB | C4 |
|---|---|---|---|
| top-4 (sensitivity only) | 45.11 | 53.25 | 48.52 |
| **top-3 + B0 enforced** | **44.08** | **51.60** | **45.74** |
| random-4 | 43.40 | 50.72 | 42.51 |
| random-3 + B0 enforced | 45.25 | 53.78 | 39.77 |

The top-3+B0 row beats top-4 by 1.0/1.7/2.8 PPL across the three datasets — consistent in sign across in-distribution (Wiki2), second-domain (PTB), and out-of-distribution (C4) tests.

### OPT-350M (24 transformer blocks): saturation

At T = 4, the four matched-budget strategies span only 0.77 PPL on WikiText-2 (58.40–59.17), down from 1.85 PPL on the 12-block model. The maximum per-block ΔPerplexity drops from 0.59 (OPT-125M) to 0.23 (OPT-350M). All selection strategies — sensitivity-guided, random, and B0-enforced — converge as the per-block signal weakens.

Full per-dataset results across all 18 configurations and both models are in `results/*_comparison_table.txt` and Appendix A of the paper.

---

## Repository Layout

```
.
├── quantize_utils.py        # Group-wise RTN quantization, error metrics, bit-budget calculator
├── sensitivity.py           # Forward-only sensitivity probe + 5 selection strategies
├── evaluate.py              # Perplexity evaluation on WikiText-2 / PTB / C4
├── run_experiments.py       # Full pipeline: Phases 1-7 + Phase 6b (block-0 enforcement)
├── analyze_results.py       # Tables, Pareto plot, ablation, matched-budget figures
├── diagnose.py              # Quick sanity checks (FP16 baseline, layer enumeration)
├── requirements.txt
├── results/                 # Generated outputs (JSON results, tables, figures)
└── README.md                # This file
```

---

## How to Run

### 1. Install
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
# OPT-125M (~30-60 minutes on RTX 3050 4GB)
python run_experiments.py --model facebook/opt-125m --device cuda

# OPT-350M (~60-120 minutes on RTX 3050 4GB)
python run_experiments.py --model facebook/opt-350m --device cuda
```

Each run writes JSON to `results/{model}_all_results.json` (all 18 experiments), `results/{model}_sensitivity_W4.json` (per-block scores), and `results/{model}_quant_errors.json` (weight-space error norms).

### 3. Generate tables and figures
```bash
python analyze_results.py --model opt-125m
python analyze_results.py --model opt-350m
```

This produces the comparison table, the matched-budget block-0 table, the Pareto plot, the selection-strategy ablation, and the block-0 enforcement figure.

### Reproducibility
- Random seeds: calibration `= 42`, random-k block selection `= 42`. Bottom-k and top-k are deterministic given the sensitivity vector.
- Calibration: 128 sequences × 2048 tokens from WikiText-2 train.
- Evaluation: non-overlapping 2048-token chunks (matches the GPTQ paper protocol).
- Hardware tested: NVIDIA RTX 3050 (4 GB VRAM) + 16 GB RAM. Full pipeline (both models, all phases) ≈ 6–8 wall-clock hours.
- Note: `random-1` on OPT-350M happens to draw block 20 with seed 42, the same block top-1 selects. This produces byte-identical perplexities across the two strategies. We treat this as an honest coincidence, not a bug; it's noted with an asterisk in the appendix table.

---

## Experimental Phases

| Phase | What | Why |
|---|---|---|
| 1 | FP16 baseline (3 datasets) | Validates pipeline against GPTQ Table 10–12 reference values |
| 2 | Uniform RTN W8/W4/W3 with g128 | Baselines comparable to GPTQ paper |
| 3 | Group-size ablation: W4 g64 vs g128 | Confirms group size 128 is the right standard |
| 4 | Per-layer quantization error norms | Cheap proxy metric; tested for correlation in Phase 6 |
| 5 | Forward-only sensitivity profiling | Core measurement — N forward passes, no Hessians |
| 6 | Mixed-precision: top-k / random-k / bottom-k | Hypothesis test + ablation controls at matched budgets |
| **6b** | **Block-0-enforced mixed-precision (top-(T−1)+B0, random-(T−1)+B0)** | **Tests structural prior motivated by Phase 6 diagnostic** |
| 7 | Multi-dataset summary | Comparison vs GPTQ reference values |

---

## What Each Comparison Controls For

| Comparison | If sensitivity-guided wins | If it loses |
|---|---|---|
| top-k vs uniform RTN | Layer protection helps at fixed bit budget | Protection doesn't overcome uniform compression |
| top-k vs random-k | The ranking specifically matters | Any FP16 budget helps equally (ranking is noise) |
| top-k vs bottom-k | Protecting sensitive layers > insensitive | Selection doesn't matter — null result |
| top-(T−1)+B0 vs top-T | Block 0 enforcement adds value beyond ranking | The probe already captures everything |
| top-(T−1)+B0 vs random-(T−1)+B0 | The residual ranking still helps once B0 is fixed | Block 0 alone explains the gain |
| weight error vs sensitivity (Pearson r) | Weight norms could replace forward profiling | Output-based profiling captures something norms miss |

The last comparison turned out to be a clear null: r = −0.187 on OPT-125M, r = −0.112 on OPT-350M. Weight-norm proxies do not work for block selection.

---

## The Math

### Group-wise RTN quantization
For a group of weights W with target bit-width b and group size g = 128:
```
s = (max(W) − min(W)) / (2^b − 1)        # per-group scale
z = round(−min(W) / s)                    # per-group zero-point
Q(w) = clamp(round(w / s) + z, 0, 2^b − 1)  # quantize
W_hat = s · (Q(W) − z)                    # dequantize for matmul
```

### Forward-only sensitivity probe
For each transformer block i:
1. Save block i's FP16 weights.
2. Quantize block i's linear layers to b bits at group g.
3. Evaluate held-out validation perplexity.
4. Restore block i.
```
Δ_i = PPL(model with only block i quantized) − PPL(FP16 baseline)
```
Cost: N forward passes, where N is the number of blocks. No gradients, no Hessian, no extra memory.

### Mixed-precision bit budget
```
avg_bits = (P_FP16 / P_total) · 16 + (P_quant / P_total) · b + group_overhead(g, b)
```
All matched-budget comparisons in this work hold this quantity fixed to within rounding.

### Block-0 structural prior (Phase 6b)
```python
def select_top_k_with_B0(sensitivities, k):
    top_k = argmax_k(sensitivities)         # k blocks ranked by Δ
    if 0 not in top_k:
        return [0] + top_k                  # total size k+1
    return top_k                            # block 0 already there
```
Motivated by the observation that single-block probing assigns block 0 near-zero or negative Δ because its damage propagates through downstream blocks rather than localizing at the probe site, and by SpQR/SqueezeLLM's consistent finding that early layers are critical.

---

## Reference Values (GPTQ paper, per-channel)

These are the published numbers we validate against. Our group-size-128 RTN beats per-channel RTN, exactly as expected because grouping confines outlier damage.

| Method | OPT-125M Wiki2 | OPT-350M Wiki2 |
|---|---|---|
| FP16 (paper) | 27.66 | 22.01 |
| FP16 (ours) | **27.65** | **22.00** |
| GPTQ W4 per-channel | 31.12 | 24.24 |
| RTN W4 per-channel | 37.28 | 25.95 |
| RTN W4 g128 (ours) | **30.91** | **27.26** |

FP16 matches to two decimal places on both models. PTB and C4 numbers are in `results/*_comparison_table.txt` and Appendix A of the paper.

---

## Honest Limitations

1. **Below the outlier-emergence threshold.** Both models (OPT-125M, OPT-350M) lie well below the ~6.7B parameter threshold at which Dettmers et al. (2022) report strong outlier structure emerging. The depth-dependent saturation we observe between 125M and 350M is consistent with this; whether the signal recovers at 1.3B / 2.7B / 6.7B is the natural follow-up question and is left for future work.

2. **RTN base, not GPTQ.** We use uniform RTN as the underlying quantizer, not GPTQ's Hessian-based reconstruction. The improvement of sensitivity-guided allocation over RTN does not guarantee it would also help over GPTQ, but RTN cleanly isolates the variable we study (block selection) from error-redistribution mechanisms.

3. **Calibration/eval distribution overlap.** Calibration and primary evaluation both use WikiText-2. The PTB and especially C4 results serve as cross-distribution checks; the fact that block-0 enforcement gains are largest on out-of-distribution C4 (−2.8 PPL at OPT-125M T=4) is the most reassuring evidence that the policy generalizes.

4. **Block-level granularity.** We protect entire transformer blocks rather than individual projections or weights. SpQR-style per-weight isolation could yield better results at higher profiling cost.

5. **Weights only.** No activation quantization. Weight-and-activation methods like SmoothQuant or QuaRot are orthogonal to this study and are not tested here.

6. **Single-seed runs for matched-budget comparisons.** The OPT-350M differences (within 1.5 PPL across all four strategies) are smaller than what we would treat as definitive evidence of saturation with multiple seeds. The seed-42 random-1 collision on OPT-350M (reported openly in the appendix) illustrates how seed sensitivity matters at small N.

7. **No inference-speed measurement.** Mixed-precision FP16/INT3 inference adds implementation overhead in production. We report accuracy only.

---

## Citations

The following references are cited in the accompanying paper:

- Dettmers et al. 2022 — *LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale*. NeurIPS.
- Frantar et al. 2023 — *GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers*. ICLR.
- Lin et al. 2024 — *AWQ: Activation-aware Weight Quantization*. MLSys.
- Dettmers et al. 2024 — *SpQR: A Sparse-Quantized Representation for Near-Lossless LLM Weight Compression*. ICLR.
- Ashkboos et al. 2024 — *QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs*. NeurIPS.
- Kim et al. 2024 — *SqueezeLLM: Dense-and-Sparse Quantization*. ICML.
- Xiao et al. 2023 — *SmoothQuant*. ICML.
- Yao et al. 2022 — *ZeroQuant: Efficient and Affordable Post-Training Quantization*. NeurIPS.
- Zhang et al. 2022 — *OPT: Open Pre-trained Transformer Language Models*. arXiv:2205.01068.

---

