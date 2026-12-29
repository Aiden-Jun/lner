# LNER - Lightweight Language Model for Code Completion

LNER is a GPT-style language model built with PyTorch. It generates code completions using custom-trained transformer models for Python and C++.

## Features

- Custom byte-level BPE tokenizer
- Decoder-only Transformer with causal self-attention
- GPU-accelerated training with CUDA
- Lazy dataset loading
- Cross-device inference (CUDA, Apple MPS, CPU)
- PySide6 desktop code editor
- Syntax highlighting and ghost-text suggestions
- Background completion generation

## Model Architecture

| Parameter | Value |
|---|---:|
| Transformer layers | 6 |
| Attention heads | 8 |
| Model dimension | 256 |
| Feed-forward dimension | 1,024 |
| Vocabulary size | 12,000 |
| Context length | 256 tokens |

## Requirements

- Python
- PyTorch
- Hugging Face Tokenizers
- PySide6
- psutil

Install dependencies:

```bash
pip install torch tokenizers PySide6 psutil
```

## Overview

LNER was built to explore language model development, from tokenization and transformer implementation to training and integration.

It is designed for short code completions rather than complex code generation.

## Future Work

- Expand training datasets
- Improve completion quality
- Add performance benchmarks
- Optimize inference speed

## v2 model (branch `model-v2`)

v2 is a rewrite of the model and training pipeline, in `v2/`. v1 (`training.py`, `models/python_model.pt`, `models/cpp_inline_10m.pt`) is unchanged, so the two can be compared with `compare.py`.

What changed from v1:

| | v1 | v2 |
|---|---|---|
| Training examples | one line each, padded to 256 tokens (~96% padding) | whole files packed into one stream, separated by `<\|endoftext\|>` |
| Code after the cursor | ignored | fill-in-the-middle: half of training is suffix → prefix → middle, so it can use what comes after the cursor |
| Architecture | learned positions, LayerNorm, GELU | RoPE, RMSNorm, SwiGLU, tied embeddings, flash attention |
| Size (small preset) | 11M params, 256-token context | ~20M params, 512-token context |
| Training | fixed LR schedule, no validation | warmup + cosine, grad clipping, bf16 on CUDA, held-out validation, best-checkpoint saving, `--resume` |
| Data | as-is | drops minified/generated/binary files and exact duplicates |
| Inference | samples at temperature 0.7, recomputes everything each token | greedy by default, KV cache, stops at end of line or block, token healing (no more `import numpy as  numpy`) |

### Usage

```bash
pip install -r requirements.txt

# 1. Tokenizer + token files (folders of source, .jsonl/.json.gz/.parquet dataset files, or a big .txt)
python -m v2.prepare --name python --input path/to/python/code another/folder

# 2. Train (~20M params). Add --compile on an NVIDIA GPU. Ctrl-C safe: rerun with --resume.
python -m v2.train --name python

# 3. Try it
python -m v2.complete --model models/v2/python.pt "def read_json(path):\n    with open(path) as f:\n        return "

# 4. Compare with v1 on held-out files
python compare.py --lang python
```

Use `--name cpp` (and `--lang cpp` for `compare.py`) for C++. Tests: `python -m unittest discover tests -v`.

### Training data

About 1-3 GB of clean code per language suits the small preset; more helps. Good sources:
- Hugging Face: `codeparrot/codeparrot-clean` (Python, `.json.gz` shards), `bigcode/the-stack-dedup` (any language, `.parquet`, gated: accept terms first; reading it needs `pip install pyarrow`). Download a few shards and pass the folder to `--input`.
- Or `git clone --depth 1` well-written repos and pass the folders.
