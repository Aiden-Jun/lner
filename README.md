# lner

A small model that finishes Python code as you type, trained from scratch.

It has 20 million parameters (tiny next to chat models), which is enough to learn the patterns of Python:
imports, names, common calls and how lines usually end. It runs on a laptop and a suggestion takes
about 40 ms. It completes code; it doesn't chat, explain or write programs from a description.

## How well it works

Tested on Python files it never saw during training:

| | Old model (v1) | Current model (v2) |
|---|---|---|
| Finishes the line exactly right | 0% | 25% |
| Also reading the code after the cursor | – | 27% |
| How close a typical suggestion is (0–1) | 0.13 | 0.59 |
| Time per suggestion | 130 ms | 37 ms |

Some real suggestions (▌ is the cursor):

```text
import pandas as ▌                  →  pd
for i, item in enum▌                →  erate(item):
except ▌                            →  ValueError:
with open(path) as f:
    ▌                               →  data = json.load(f)   (when `return data` comes after)
```

It's good at continuing patterns and weak at logic: it will happily write a plausible but wrong
function body, so treat suggestions like autocomplete, not like answers.

## Try it

```bash
pip install -r requirements.txt
python -m v2.complete --model models/v2/python.pt "import numpy as "
```

From Python:

```python
from v2.complete import Completer

c = Completer("models/v2/python.pt")
c.complete("def add(a, b):\n    return ")             # the rest of the line
c.complete(code_before, suffix=code_after)             # fill a gap using the code after the cursor
c.complete(code_before, stop="block")                  # several lines
```

## Train your own

The included model was trained for about 17 hours on a Mac, on 2 GB of Python from
[codeparrot-clean](https://huggingface.co/datasets/codeparrot/codeparrot-clean). Download a few of its
`.json.gz` files (or point it at any folders of code), then:

```bash
python -m v2.prepare --name python --input path/to/data   # clean the code and build the tokenizer
python -m v2.train --name python                           # train; stop any time, continue with --resume
python compare.py --lang python                            # score it against the old model
```

Training works on Apple Silicon, NVIDIA GPUs or the CPU. The same steps work for other languages,
for example `--name cpp --lang cpp`.

## What's in here

- `v2/`: the model, training and completion code
- `models/v2/`, `tokenizers/v2/`: the trained Python model
- `v1/`, `models/v1/`, `tokenizers/v1/`: the first version, kept to compare against
- `compare.py`: the test behind the table above
- `scripts/`: a launcher that trains on a Mac without it falling asleep
- `tests/`: run with `python -m unittest discover tests`

MIT licensed.
