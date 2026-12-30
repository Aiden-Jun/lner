"""Code completion with a trained v2 model.

    from v2.complete import Completer
    c = Completer("models/v2/python.pt")
    c.complete("def add(a, b):\n    return ")              # rest of the line
    c.complete(prefix, suffix=code_after_cursor)            # fill-in-the-middle
    c.complete(prefix, stop="block")                        # several lines

CLI:
    python -m v2.complete --model models/v2/python.pt "import numpy as "
    python -m v2.complete --model models/v2/python.pt --file some.py   # cursor at <CURSOR>
"""

import argparse
import time
from pathlib import Path

import torch

from .model import load_checkpoint, pick_device
from .tokenizer import CodeTokenizer

REPO = Path(__file__).resolve().parents[1]


def _resolve(path):
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return REPO / p


def _indent(line):
    return len(line) - len(line.lstrip(" \t"))


class Completer:
    def __init__(self, model_path, tokenizer_path=None, device=None):
        self.device = pick_device(device)
        self.model, ckpt = load_checkpoint(_resolve(model_path), self.device)
        self.model.eval()
        self.tok = CodeTokenizer.load(_resolve(tokenizer_path or ckpt["tokenizer"]))
        self.seq_len = self.model.cfg.seq_len
        V = self.model.cfg.vocab_size
        self._tb = self.tok.token_bytes
        banned = torch.zeros(V, dtype=torch.bool)
        banned[self.tok.vocab_size:] = True  # padding ids
        for i in (self.tok.pad_id, self.tok.fim_prefix_id, self.tok.fim_suffix_id, self.tok.fim_middle_id):
            banned[i] = True
        self._base_mask = torch.zeros(V).masked_fill(banned, float("-inf")).to(self.device)
        self._heal_cache = {}

    def _heal_mask(self, prefix_bytes):
        """Allowed next tokens while the bytes of the prompt's removed last token are being rebuilt:
        tokens that start with all of them, or that are a shorter piece of them (the rest then comes
        from later tokens). The shorter pieces matter for whitespace: the tokenizer gives an indent's
        last space to the word after it ("\\n       " + " self"), so a prompt ending in "\\n        "
        must be allowed to continue as the shorter indent token."""
        m = self._heal_cache.get(prefix_bytes)
        if m is None:
            allowed = torch.zeros(self.model.cfg.vocab_size, dtype=torch.bool)
            for i, b in enumerate(self._tb):
                if b and (b.startswith(prefix_bytes) or prefix_bytes.startswith(b)):
                    allowed[i] = True
            m = allowed.to(self.device)
            if len(self._heal_cache) > 4096:
                self._heal_cache.clear()
            self._heal_cache[prefix_bytes] = m
        return m

    @staticmethod
    def _sample(logits, temperature, top_p):
        if temperature <= 0:
            return int(torch.argmax(logits))
        probs = torch.softmax(logits / temperature, dim=-1)
        if top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            drop = torch.cumsum(sp, dim=-1) - sp > top_p
            sp = sp.masked_fill(drop, 0.0)
            return int(si[torch.multinomial(sp / sp.sum(), 1)])
        return int(torch.multinomial(probs, 1))

    @staticmethod
    def _stop_at(text, stop, base_indent):
        """Index to cut the completion at, or None to keep going."""
        if stop == "line":
            start = 0
            while True:
                j = text.find("\n", start)
                if j == -1:
                    return None
                if text[:j].strip():
                    return j
                start = j + 1
        if stop == "block":
            lines = text.split("\n")
            offset = len(lines[0]) + 1
            for k, line in enumerate(lines[1:], start=1):
                complete = k < len(lines) - 1
                if (complete and not line.strip() and "".join(lines[:k]).strip()) or \
                        (line.strip() and _indent(line) < base_indent):
                    return offset - 1
                offset += len(line) + 1
        return None

    @torch.no_grad()
    def complete(self, prefix, suffix="", max_new_tokens=64, temperature=0.0, top_p=0.95,
                 stop="line", heal=True):
        """Continue `prefix`. If `suffix` (the code after the cursor) has content, fill in the middle.
        stop: "line" (until the end of the first line with content), "block" (until a blank line or dedent),
        or None (until end of text or max_new_tokens)."""
        tok = self.tok
        max_new_tokens = max(1, min(max_new_tokens, self.seq_len // 2))
        budget = self.seq_len - max_new_tokens - 4
        prefix_ids = tok.encode(prefix)

        healed = b""
        if heal and prefix_ids and self._tb[prefix_ids[-1]]:
            healed = self._tb[prefix_ids[-1]]
            prefix_ids = prefix_ids[:-1]
            # Trailing whitespace can span several tokens ("\n  " + "  "); take all of it back, since
            # before code the tokenizer would have split it differently ("\n   " + " return").
            while (healed.isspace() and len(healed) < 64 and prefix_ids
                   and self._tb[prefix_ids[-1]] and self._tb[prefix_ids[-1]].isspace()):
                healed = self._tb[prefix_ids[-1]] + healed
                prefix_ids = prefix_ids[:-1]

        if suffix and suffix.strip():
            suffix_ids = tok.encode(suffix)[: budget // 4]
            keep = budget - len(suffix_ids)
            prompt = [tok.fim_suffix_id] + suffix_ids + [tok.fim_prefix_id] + prefix_ids[-keep:] + [tok.fim_middle_id]
        else:
            prompt = prefix_ids[-budget:]
            if len(prefix_ids) <= budget:
                prompt = [tok.eot_id] + prompt  # documents start after <|endoftext|> in training

        base_indent = _indent(prefix.rsplit("\n", 1)[-1])
        caches = self.model.new_caches(1, self.device)
        x = torch.tensor([prompt], dtype=torch.long, device=self.device)
        logits, _ = self.model(x, caches=caches, pos=0, last_only=True)
        pos = len(prompt)
        out = b""
        text = ""
        remaining = healed  # bytes of the removed token not yet generated again
        for i in range(max_new_tokens):
            l = logits[0, -1].float() + self._base_mask
            if remaining:
                l = l.masked_fill(~self._heal_mask(remaining), float("-inf"))
            nid = self._sample(l, temperature, top_p)
            if nid == tok.eot_id:
                break
            b = self._tb[nid]
            remaining = remaining[len(b):] if remaining.startswith(b) else b""
            out += b
            text = out[len(healed):].decode("utf-8", errors="ignore")
            cut = self._stop_at(text, stop, base_indent)
            if cut is not None:
                return text[:cut]
            if pos >= self.seq_len:
                break
            logits, _ = self.model(torch.tensor([[nid]], device=self.device), caches=caches, pos=pos, last_only=True)
            pos += 1
        return out[len(healed):].decode("utf-8", errors="ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?", help=r"text before the cursor; \n and \t are expanded")
    ap.add_argument("--model", default="models/v2/python.pt")
    ap.add_argument("--file", help="file containing <CURSOR>; text after it is used as the suffix")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--stop", choices=["line", "block", "none"], default="line")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--no-heal", action="store_true")
    ap.add_argument("--device")
    args = ap.parse_args(argv)

    if args.file:
        text = Path(args.file).read_text()
        prefix, _, suffix = text.partition("<CURSOR>")
    elif args.prompt is not None:
        prefix, suffix = args.prompt.replace("\\n", "\n").replace("\\t", "\t"), args.suffix
    else:
        ap.error("give a prompt or --file")
    c = Completer(args.model, device=args.device)
    t0 = time.time()
    out = c.complete(prefix, suffix, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                     stop=None if args.stop == "none" else args.stop, heal=not args.no_heal)
    print(f"{prefix}\033[2m{out}\033[0m{suffix}")
    print(f"\n[{(time.time() - t0) * 1000:.0f} ms]")


if __name__ == "__main__":
    main()
