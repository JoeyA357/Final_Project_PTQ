# Sensitivity-Guided Layer-Selective Precision Allocation in LLM Post-Training Quantization

## Research Question

**Does keeping the most quantization-sensitive transformer blocks in FP16 outperform uniform quantization at the same average bit-width?**

This is a **controlled experiment** (not a deployable system) focused on hypothesis testing.

---

## Project Classification

**A small innovation inspired by course material, evaluated properly.**

- **Clear question:** stated above
- **Method:** Per-block sensitivity profiling → ranked selection → mixed-precision quantization
- **Evidence:** WikiText-2, PTB, and C4 perplexity on OPT-125M/350M, compared against uniform RTN and published GPTQ numbers
- **Ablations:** top-k vs random-k vs bottom-k block selection, varying k, group size (g64 vs g128), quantization error norms as proxy metric, error-vs-sensitivity correlation
- **Honest limitations:** documented in Section 9 below

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run experiments
```bash
# OPT-125M (~30-60 minutes on RTX 3050)
python run_experiments.py --model facebook/opt-125m --device cuda

# OPT-350M (~60-120 minutes on RTX 3050)
python run_experiments.py --model facebook/opt-350m --device cuda
```

### 3. Generate analysis and plots
```bash
python analyze_results.py --model opt-125m
python analyze_results.py --model opt-350m
```

---

## Experimental Phases

| Phase | What | Why |
|-------|------|-----|
| 1 | FP16 baseline (all 3 datasets) | Validates setup against published FP16 numbers |
| 2 | Uniform RTN W8/W4/W3 (g128) | Baselines comparable to GPTQ paper |
| 3 | Group size ablation (W4: g64 vs g128) | Isolates grouping influence (point 2 of review) |
| 4 | Quantization error norms | Proxy metric: correlates with but ≠ output damage |
| 5 | Sensitivity profiling | Core contribution: per-block ΔPerplexity ranking |
| 6 | Mixed-precision: top-k / random-k / bottom-k | Hypothesis test + ablation controls |
| 7 | Results summary | Multi-dataset comparison table |

---

## Output Files

| File | Description |
|------|-------------|
| `*_all_results.json` | All experiment results with multi-dataset perplexities |
| `*_sensitivity_W4.json` | Per-layer sensitivity scores |
| `*_quant_errors.json` | Per-layer quantization error norms (W4 and W3) |
| `*_block_sensitivity_bars.png` | **Bar chart of per-block sensitivity** |
| `*_sensitivity_heatmap.png` | Block × component heatmap |
| `*_ppl_vs_bits.png` | **Perplexity vs. compression Pareto plot** |
| `*_ablation.png` | **Top-k vs random-k vs bottom-k comparison** |
| `*_error_norms.png` | Per-layer weight error at W4 and W3 |
| `*_error_vs_sensitivity.png` | **Correlation: weight error vs output sensitivity** |
| `*_comparison_table.txt` | Multi-dataset results vs GPTQ paper |

---

## The Math You Need to Explain

### 1. Uniform Quantization (Survey Section 2)
```
Q(w) = clamp( round(w/s) + z,  0,  2^b - 1 )
s = (max(W) - min(W)) / (2^b - 1)
z = round(-min(W) / s)
W_hat = s * (Q(w) - z)
```

### 2. Group-wise Quantization (Yao et al., 2022)
Partition each row into groups of g=128 weights, each with its own scale factor. Outlier damage is confined to one group instead of the entire row.

### 3. Our Sensitivity Metric
```
sensitivity(block_i) = PPL(model with block_i quantized to W4) - PPL(FP16 model)
```
Full downstream perturbation analysis: captures actual output damage, not just local weight error.

### 4. Mixed-Precision Bit Budget
```
avg_bits = (k × params_per_block × 16 + (N-k) × params_per_block × b) / total_params
```

### 5. Quantization Error Norm (proxy metric)
```
relative_error(layer) = ‖W - W_hat‖_F / ‖W‖_F
```
Cheap to compute (no forward pass). If it correlates with sensitivity, weight norms could replace expensive profiling. If not, that validates our output-based approach.

### 6. Perplexity
```
PPL = exp( -1/N × Σ log P(t_i | t_1,...,t_{i-1}) )
```

---

## Comparison Points from Literature

### WikiText-2 (GPTQ Table 10, per-channel)
| Method | OPT-125M | OPT-350M |
|--------|----------|----------|
| FP16 | 27.66 | 22.01 |
| GPTQ W4 | 31.12 | 24.24 |
| GPTQ W3 | 53.85 | 33.79 |
| RTN W4 | 37.28 | 25.95 |
| RTN W3 | ~1300 | 64.57 |

### Penn Treebank (GPTQ Table 11, per-channel)
| Method | OPT-125M | OPT-350M |
|--------|----------|----------|
| FP16 | 32.55 | 26.08 |
| GPTQ W4 | 36.96 | 28.85 |
| RTN W4 | 45.01 | 31.12 |

### C4 (GPTQ Table 12, per-channel)
| Method | OPT-125M | OPT-350M |
|--------|----------|----------|
| FP16 | 24.60 | 20.71 |
| GPTQ W4 | 26.97 | 22.61 |
| RTN W4 | 31.62 | 23.93 |

**Note:** These are per-channel (no grouping). Our g128 RTN should perform better than their per-channel RTN. This is expected and should be noted in your paper.

---

## Ablation Logic (what each control proves)

| Comparison | If guided wins | If guided loses |
|-----------|---------------|-----------------|
| **Top-k vs Uniform** | Layer protection helps at same bit budget | Protection doesn't overcome uniform compression |
| **Top-k vs Random-k** | The sensitivity ranking specifically matters | Any FP16 layers help equally (ranking is noise) |
| **Top-k vs Bottom-k** | Protecting sensitive layers > protecting insensitive | Doesn't matter which layers you protect |
| **g64 vs g128** | Finer groups help (outlier damage is local) | g128 is sufficient |
| **Error norms vs Sensitivity** | Weight error is a cheap proxy | Output-based profiling captures something weight norms miss |

---

## Reproducibility Details

- **Random seeds:** calibration=42, random block selection=42
- **Calibration data:** 128 sequences × 2048 tokens from WikiText-2 train
- **Evaluation:** non-overlapping 2048-token chunks, same as GPTQ paper
- **Tokenizer:** default OPT tokenizer (GPT-2 BPE)
- **Group size:** 128 (default), 64 (ablation)
- **Framework:** PyTorch + HuggingFace Transformers

---

## Honest Limitations

1. **Small models only:** OPT-125M/350M are below the ~6.7B threshold where Dettmers et al. (2022) showed outlier structure emerges most strongly. Our results may underestimate the benefit of sensitivity-guided allocation on larger models.

2. **RTN baseline, not GPTQ:** We use RTN (no Hessian compensation). The improvement from sensitivity-guided allocation over RTN doesn't guarantee it would also help over GPTQ. However, RTN isolates the variable we care about (layer selection) without confounding it with error redistribution.

3. **Calibration/eval overlap on WikiText-2:** Calibration and primary evaluation both use WikiText-2. Our PTB and C4 evaluations address this — C4 in particular is a genuine OOD test since we calibrate on WikiText-2.

4. **Block-level granularity:** We protect entire blocks, not individual layers. Finer-grained selection could yield better results at higher profiling cost.

5. **No activation quantization:** We only quantize weights (W-only PTQ). Weight-and-activation quantization (as in SmoothQuant, QuaRot) is not tested.

6. **No inference speed measurement:** We measure accuracy impact only. In deployment, mixed-precision adds implementation complexity.
