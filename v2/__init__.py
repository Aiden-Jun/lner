"""LNER v2: a small code-completion model.

The original model is in v1/, kept unchanged as a baseline for compare.py.

    python -m v2.prepare   build tokenizer + packed token files from raw source code
    python -m v2.train     train a model
    python -m v2.complete  try completions from the command line
    python compare.py      score v1 against v2 on held-out code
"""
