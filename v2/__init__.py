"""LNER v2: a small code-completion model.

Lives next to v1 (training.py / gui.py), which is left untouched so the two can be compared.

    python -m v2.prepare   build tokenizer + packed token files from raw source code
    python -m v2.train     train a model
    python -m v2.complete  try completions from the command line
    python compare.py      score v1 against v2 on held-out code
"""
