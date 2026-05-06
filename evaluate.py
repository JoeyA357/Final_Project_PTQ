"""
evaluate.py — Perplexity Evaluation on WikiText-2, Penn Treebank, and C4
=========================================================================

REFERENCE NUMBERS FROM GPTQ PAPER (Frantar et al., 2023):

  WikiText-2 (Table 10, per-channel / no grouping):
    OPT-125M  FP16: 27.66   GPTQ W4: 31.12   RTN W4: 37.28   GPTQ W3: 53.85
    OPT-350M  FP16: 22.01   GPTQ W4: 24.24   RTN W4: 25.95   GPTQ W3: 33.79

  Penn Treebank (Table 11, per-channel):
    OPT-125M  FP16: 32.55   GPTQ W4: 36.96   RTN W4: 45.01   GPTQ W3: 65.18
    OPT-350M  FP16: 26.08   GPTQ W4: 28.85   RTN W4: 31.12   GPTQ W3: 39.48

  C4 (Table 12, per-channel):
    OPT-125M  FP16: 24.60   GPTQ W4: 26.97   RTN W4: 31.62   GPTQ W3: 39.05
    OPT-350M  FP16: 20.71   GPTQ W4: 22.61   RTN W4: 23.93   GPTQ W3: 28.34
"""

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
import math


# ============================================================================
# DATASET LOADING
# ============================================================================

def get_wikitext2(tokenizer, max_length=2048, split="test"):
    """
    Load and tokenize WikiText-2.
    Standard setup from GPTQ: concatenate all text, split into non-overlapping
    chunks of max_length tokens.
    """
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]

    n_chunks = input_ids.numel() // max_length
    input_ids = input_ids[: n_chunks * max_length]
    input_ids = input_ids.reshape(n_chunks, max_length)
    return input_ids


def get_ptb(tokenizer, max_length=2048, split="test"):
    """
    Load Penn Treebank directly from the canonical Zaremba LSTM repo.
    This is the same PTB version used by GPT-2, GPTQ, and most LM papers.
    No HuggingFace dataset library needed (the script-based version is deprecated).
    """
    import urllib.request
    import os

    cache_dir = os.path.expanduser("~/.cache/ptb_text")
    os.makedirs(cache_dir, exist_ok=True)

    split_to_file = {
        "train": "ptb.train.txt",
        "validation": "ptb.valid.txt",
        "test": "ptb.test.txt",
    }
    fname = split_to_file[split]
    local_path = os.path.join(cache_dir, fname)

    if not os.path.exists(local_path):
        url = f"https://raw.githubusercontent.com/wojzaremba/lstm/master/data/{fname}"
        print(f"  Downloading PTB {split} from {url}")
        urllib.request.urlretrieve(url, local_path)

    with open(local_path, "r", encoding="utf-8") as f:
        text = f.read()

    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]

    n_chunks = input_ids.numel() // max_length
    if n_chunks == 0:
        print(f"  WARNING: PTB {split} only has {input_ids.numel()} tokens "
              f"(< {max_length}). Using as one chunk.")
        input_ids = input_ids.unsqueeze(0)
    else:
        input_ids = input_ids[: n_chunks * max_length]
        input_ids = input_ids.reshape(n_chunks, max_length)

    return input_ids


def get_c4(tokenizer, max_length=2048, split="validation", max_samples=256):
    """
    Load and tokenize a subset of C4 (Colossal Clean Crawled Corpus).

    C4 is web-crawled text — very different distribution from WikiText-2.
    Since our calibration data is from WikiText-2 train, C4 evaluation is
    a genuine out-of-distribution test.

    We use the validation split and limit to max_samples documents to keep
    evaluation tractable. Same chunking protocol as WikiText-2.

    NOTE from GPTQ paper (Table 12 footnote): "The calibration data used
    by GPTQ is sampled from the C4 training set, this task is thus not
    fully zero-shot." Since WE calibrate on WikiText-2, our C4 eval IS
    fully out-of-distribution.
    """
    dataset = load_dataset(
        "allenai/c4", "en",
        split=split,
        streaming=True,
    )

    texts = []
    for i, example in enumerate(dataset):
        if i >= max_samples:
            break
        texts.append(example["text"])

    text = "\n\n".join(texts)
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]

    n_chunks = input_ids.numel() // max_length
    if n_chunks == 0:
        input_ids = input_ids.unsqueeze(0)
    else:
        input_ids = input_ids[: n_chunks * max_length]
        input_ids = input_ids.reshape(n_chunks, max_length)

    return input_ids


def get_dataset(dataset_name, tokenizer, max_length=2048, split="test"):
    """
    Unified dataset loader.

    Args:
        dataset_name: One of "wikitext2", "ptb", "c4"
    """
    loaders = {
        "wikitext2": get_wikitext2,
        "ptb": get_ptb,
        "c4": get_c4,
    }

    if dataset_name not in loaders:
        raise ValueError(f"Unknown dataset: {dataset_name}. "
                         f"Choose from: {list(loaders.keys())}")

    return loaders[dataset_name](tokenizer, max_length=max_length, split=split)


# ============================================================================
# PERPLEXITY EVALUATION
# ============================================================================

@torch.no_grad()
def evaluate_perplexity(model, tokenizer, device="cuda", max_length=2048,
                        dataset_name="wikitext2", dataset_split="test",
                        batch_size=1):
    """
    Evaluate perplexity on the specified dataset.

    Follows the standard protocol: non-overlapping chunks, full context
    window, next-token prediction loss averaged over all tokens.

    Args:
        model: HuggingFace causal LM
        tokenizer: Corresponding tokenizer
        device: "cuda" or "cpu"
        max_length: Sequence length (2048 for OPT)
        dataset_name: "wikitext2", "ptb", or "c4"
        dataset_split: "test" for final eval, "validation" for profiling
        batch_size: Batch size (1 is safest for memory)

    Returns:
        perplexity: float
        avg_nll: average negative log-likelihood
    """
    model.eval()
    model.to(device)

    input_ids = get_dataset(dataset_name, tokenizer,
                            max_length=max_length, split=dataset_split)
    num_chunks = input_ids.shape[0]
    seq_len = input_ids.shape[1]

    total_nll = 0.0
    total_tokens = 0

    print(f"Evaluating perplexity on {dataset_name} ({dataset_split})...")
    print(f"  Chunks: {num_chunks}, Sequence length: {seq_len}")

    for i in tqdm(range(0, num_chunks, batch_size), desc=f"Eval {dataset_name}"):
        batch = input_ids[i : i + batch_size].to(device)

        outputs = model(batch)
        logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="sum"
        )

        total_nll += loss.item()
        total_tokens += shift_labels.numel()

    avg_nll = total_nll / total_tokens
    perplexity = math.exp(avg_nll)

    print(f"  {dataset_name} Perplexity: {perplexity:.2f}")
    print(f"  Avg NLL: {avg_nll:.4f}")

    return perplexity, avg_nll


def evaluate_all_datasets(model, tokenizer, device="cuda", max_length=2048,
                          batch_size=1):
    """
    Evaluate perplexity on all three standard benchmarks.

    Returns:
        results: dict mapping dataset_name -> {"perplexity": float, "nll": float}
    """
    results = {}
    for ds_name in ["wikitext2", "ptb", "c4"]:
        try:
            ppl, nll = evaluate_perplexity(
                model, tokenizer, device=device,
                max_length=max_length, dataset_name=ds_name,
                dataset_split="test", batch_size=batch_size
            )
            results[ds_name] = {"perplexity": round(ppl, 2), "nll": round(nll, 4)}
        except Exception as e:
            print(f"  WARNING: Failed to evaluate on {ds_name}: {e}")
            results[ds_name] = {"perplexity": None, "nll": None}

    return results


# ============================================================================
# CALIBRATION DATA
# ============================================================================

def get_calibration_data(tokenizer, n_samples=128, max_length=2048, seed=42):
    """
    Get calibration data from WikiText-2 train split.

    REPRODUCIBILITY DETAILS (for your paper):
        - Source: WikiText-2 training split
        - Samples: 128 random contiguous sequences
        - Sequence length: 2048 tokens
        - Random seed: 42
        - Tokenizer: default OPT tokenizer (GPT-2 BPE)
    """
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

    text = "\n\n".join(dataset["text"])
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids[0]

    torch.manual_seed(seed)
    total_tokens = input_ids.numel()
    max_start = total_tokens - max_length

    samples = []
    for _ in range(n_samples):
        start = torch.randint(0, max_start, (1,)).item()
        samples.append(input_ids[start : start + max_length].unsqueeze(0))

    calibration_data = torch.cat(samples, dim=0)
    return calibration_data
