"""Score the v1 model (training.py) against a v2 model on the same held-out code.

    python compare.py --lang python
    python compare.py --lang cpp --v2-model models/v2/cpp.pt --docs some/cpp/dir

Metrics:
  bits/byte    how well each model predicts the code (lower is better). Fair across tokenizers.
  exact        rest-of-line completion exactly right (higher is better)
  similarity   character similarity of the completion to the real rest of line, 0-1
  ms           median time per completion

Completion test: pick a line in a held-out file, cut it at a random point, and ask each model for the rest
of the line given everything above. "v2+suffix" also sees the code below the cursor (fill-in-the-middle).

Note: if v1 was trained on files that are in the eval set, its numbers are inflated.
"""

import argparse
import difflib
import json
import math
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

V1_PATHS = {
    "python": ("models/python_model.pt", "tokenizers/python_bpe_tokenizer.json"),
    "cpp": ("models/cpp_inline_10m.pt", "tokenizers/cpp_bpe_tokenizer.json"),
}


class V1:
    def __init__(self, model_path, tokenizer_path):
        import training  # v1 code, unchanged
        self.T = training
        self.m = training.Model(tokenizer_path=tokenizer_path, model_path=model_path)
        self.model, self.device = self.m.model, self.m.device

    @torch.no_grad()
    def nll_bits(self, text):
        ids = self.m.tokenizer.encode(text)
        total = 0.0
        L = self.T.SEQ_LEN
        for i in range(0, len(ids) - 1, L):
            x = torch.tensor([ids[i:i + L]], device=self.device)
            y = torch.tensor([ids[i + 1:i + 1 + L]], device=self.device)
            x = x[:, : y.shape[1]]
            logits = self.model(x)
            total += F.cross_entropy(logits[0].float(), y[0], reduction="sum").item()
        return total / math.log(2)

    @torch.no_grad()
    def complete_line(self, prefix, suffix):
        ids = self.m.tokenizer.encode(prefix)[-(self.T.SEQ_LEN - 1):] or [0]
        x = torch.tensor([ids], device=self.device)
        out = ""
        for _ in range(48):
            logits = self.model(x[:, -self.T.SEQ_LEN:])
            nid = int(torch.argmax(logits[0, -1]))
            out += self.m.tokenizer.decode([nid])
            if "\n" in out:
                break
            x = torch.cat([x, torch.tensor([[nid]], device=self.device)], dim=1)
        return out


class V2:
    def __init__(self, model_path, use_suffix=False):
        from v2.complete import Completer
        self.c = Completer(model_path)
        self.use_suffix = use_suffix

    @torch.no_grad()
    def nll_bits(self, text):
        tok, model = self.c.tok, self.c.model
        ids = [tok.eot_id] + tok.encode(text)
        L = model.cfg.seq_len
        total = 0.0
        for i in range(0, len(ids) - 1, L):
            x = torch.tensor([ids[i:i + L]], device=self.c.device)
            y = torch.tensor([ids[i + 1:i + 1 + L]], device=self.c.device)
            x = x[:, : y.shape[1]]
            logits, _ = model(x)
            total += F.cross_entropy(logits[0].float(), y[0], reduction="sum").item()
        return total / math.log(2)

    def complete_line(self, prefix, suffix):
        return self.c.complete(prefix, suffix if self.use_suffix else "", max_new_tokens=48, stop="line")


def load_docs(args):
    if args.docs:
        from v2.prepare import iter_clean_documents
        return [t for t, _ in iter_clean_documents([args.docs], args.lang)]
    path = Path(args.val_docs or f"data/v2/{args.lang}/val_docs.jsonl")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(l)["content"] for l in fh if l.strip()]


def make_cases(docs, n, rng):
    cases = []
    for doc in docs:
        offset = 0
        candidates = []
        for line in doc.split("\n"):
            stripped = line.strip()
            if len(stripped) >= 8 and not stripped.startswith(("#", "//", "/*", "*")):
                candidates.append((offset, line))
            offset += len(line) + 1
        for start, line in rng.sample(candidates, min(2, len(candidates))):
            first = len(line) - len(line.lstrip())
            cut = rng.randint(first + 1, len(line) - 2)
            cases.append((doc[: start + cut], line[cut:], doc[start + len(line):]))
    rng.shuffle(cases)
    return cases[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lang", choices=sorted(V1_PATHS), default="python")
    ap.add_argument("--v1-model")
    ap.add_argument("--v1-tokenizer")
    ap.add_argument("--v2-model", help="default models/v2/<lang>.pt")
    ap.add_argument("--val-docs", help="default data/v2/<lang>/val_docs.jsonl")
    ap.add_argument("--docs", help="evaluate on a directory or file of your own code instead")
    ap.add_argument("--cases", type=int, default=300)
    ap.add_argument("--bpb-docs", type=int, default=200)
    ap.add_argument("--show", type=int, default=8, help="print this many example completions")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    v1_model, v1_tok = V1_PATHS[args.lang]
    models = {
        "v1": V1(args.v1_model or v1_model, args.v1_tokenizer or v1_tok),
        "v2": V2(args.v2_model or f"models/v2/{args.lang}.pt"),
    }
    models["v2+suffix"] = V2.__new__(V2)
    models["v2+suffix"].c, models["v2+suffix"].use_suffix = models["v2"].c, True

    docs = load_docs(args)
    rng = random.Random(args.seed)
    bpb_docs = docs[: args.bpb_docs]
    n_bytes = sum(len(d.encode()) for d in bpb_docs)
    cases = make_cases(docs, args.cases, rng)
    print(f"{len(docs)} docs | bits/byte on {len(bpb_docs)} docs ({n_bytes / 1024:.0f} KB) | {len(cases)} completions\n")

    results, examples = {}, {}
    for name, m in models.items():
        bpb = None if name == "v2+suffix" else sum(m.nll_bits(d) for d in bpb_docs) / n_bytes
        m.complete_line("x = 1\n", "")  # warm up the device
        exact, sims, times, outs = 0, [], [], []
        for prefix, target, suffix in cases:
            t0 = time.perf_counter()
            out = m.complete_line(prefix, suffix).split("\n", 1)[0]
            times.append((time.perf_counter() - t0) * 1000)
            exact += out.rstrip() == target.rstrip()
            sims.append(difflib.SequenceMatcher(None, out, target).ratio())
            outs.append(out)
        results[name] = (bpb, exact / max(1, len(cases)), statistics.mean(sims) if sims else 0,
                         statistics.median(times) if times else 0)
        examples[name] = outs
        print(f"done {name}")

    print(f"\n{'model':<11}{'bits/byte':>10}{'exact':>9}{'similarity':>12}{'ms':>8}")
    for name, (bpb, ex, sim, ms) in results.items():
        bpb_s = f"{bpb:.3f}" if bpb is not None else "-"
        print(f"{name:<11}{bpb_s:>10}{ex:>9.1%}{sim:>12.3f}{ms:>8.0f}")

    for i, (prefix, target, _) in enumerate(cases[: args.show]):
        print(f"\n--- {prefix.rsplit(chr(10), 1)[-1]!r}")
        print(f"  truth      {target!r}")
        for name in models:
            print(f"  {name:<10} {examples[name][i]!r}")


if __name__ == "__main__":
    main()
