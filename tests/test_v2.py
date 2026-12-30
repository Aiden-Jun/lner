"""Run from the repo root:  python -m unittest discover tests -v"""

import json
import random
import tempfile
import unittest
from pathlib import Path

import torch

from v2 import prepare, train
from v2.complete import Completer
from v2.model import CodeGPT, ModelConfig, PRESETS
from v2.tokenizer import CodeTokenizer


def synthetic_corpus(root, n_files=400, seed=0):
    rng = random.Random(seed)
    names = ["value", "items", "total", "count", "result", "data", "index", "name", "path", "size"]
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n_files):
        a, b, c = rng.sample(names, 3)
        body = [
            "import os\nimport sys\n\n",
            f"def compute_{a}({b}, {c}):\n    {a} = {b} + {c}\n    return {a}\n\n",
            f"class {a.title()}Store:\n    def __init__(self, {b}):\n        self.{b} = {b}\n\n"
            f"    def get(self):\n        return self.{b}\n\n",
            f"for {b} in range({rng.randint(2, 99)}):\n    print({b})\n",
        ]
        rng.shuffle(body)
        (root / f"mod_{i}.py").write_text("".join(body) + f"\n# file {i}\n")


class ModelTests(unittest.TestCase):
    def test_kv_cache_matches_full_forward(self):
        torch.manual_seed(0)
        model = CodeGPT(ModelConfig(vocab_size=64, **PRESETS["tiny"])).eval()
        idx = torch.randint(0, 64, (1, 20))
        full, _ = model(idx)
        caches = model.new_caches(1, "cpu")
        out, _ = model(idx[:, :12], caches=caches, pos=0)
        steps = [out[:, -1]]
        for t in range(12, 20):
            o, _ = model(idx[:, t:t + 1], caches=caches, pos=t)
            steps.append(o[:, -1])
        cached = torch.stack(steps[:-1], dim=1)
        torch.testing.assert_close(cached, full[:, 11:19], atol=1e-4, rtol=1e-4)

    def test_rejects_too_long(self):
        model = CodeGPT(ModelConfig(vocab_size=64, **PRESETS["tiny"]))
        with self.assertRaises(ValueError):
            model(torch.zeros(1, 129, dtype=torch.long))


class DataTests(unittest.TestCase):
    def test_fim_split_reconstructs(self):
        rng = random.Random(0)
        seg = "def f(x):\n    y = x * 2\n    return y\n\nprint(f(3))\n"
        for _ in range(200):
            p, m, s = prepare.fim_split(seg, rng)
            self.assertEqual(p + m + s, seg)

    def test_segments_reconstruct(self):
        text = "".join(f"line {i}\n" for i in range(500))
        segs = prepare.split_segments(text, 300)
        self.assertEqual("".join(segs), text)
        self.assertTrue(all(len(s) <= 300 for s in segs))

    def test_clean_rejects_junk(self):
        self.assertIsNone(prepare.clean_document("x"))
        self.assertIsNone(prepare.clean_document("a" * 2000 + "\n" + "b\n" * 10))
        self.assertIsNone(prepare.clean_document("# Code generated. DO NOT EDIT.\n" + "x = 1\n" * 20))
        self.assertEqual(prepare.clean_document("x = 1\r\ny = 2\r\nz = x + y  # padding text"),
                         "x = 1\ny = 2\nz = x + y  # padding text\n")

    def test_reads_dataset_shards(self):
        import gzip
        with tempfile.TemporaryDirectory() as d:
            with gzip.open(Path(d) / "file-0001.json.gz", "wt") as f:
                for i in range(3):
                    f.write(json.dumps({"content": f"def f{i}():\n    return {i} + {i} * {i}  # text\n"}) + "\n")
            self.assertEqual(len(list(prepare.iter_clean_documents([d], "python"))), 3)

    def test_split_stream(self):
        lines = ["x = 1\n"] * 250 + ["\n", "def f():\n"] + ["    pass\n"] * 5
        docs = list(prepare._split_stream(lines))
        self.assertEqual(len(docs), 2)
        self.assertTrue(docs[1].startswith("def f():"))
        sep = list(prepare._split_stream(["a\n", "<SEP>\n", "b\n"], separator="<SEP>"))
        self.assertEqual(sep, ["a\n", "b\n"])


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        synthetic_corpus(root / "src")
        cls.tok_path = root / "tok.json"
        cls.data_dir = root / "data"
        cls.model_path = root / "model.pt"
        prepare.main(["--name", "t", "--input", str(root / "src"), "--lang", "python",
                      "--tokenizer", str(cls.tok_path), "--out-dir", str(cls.data_dir),
                      "--vocab-size", "512", "--val-permille", "100", "--seq-len", "128"])
        cls.best = train.main(["--name", "t", "--data-dir", str(cls.data_dir), "--out", str(cls.model_path),
                               "--preset", "tiny", "--device", "cpu", "--batch-size", "16", "--grad-accum", "1",
                               "--max-steps", "1200", "--warmup", "50", "--eval-every", "400",
                               "--eval-iters", "5", "--log-every", "400", "--lr", "3e-3"])
        cls.c = Completer(cls.model_path, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_prepared_files(self):
        meta = json.loads((self.data_dir / "meta.json").read_text())
        self.assertGreater(meta["train_tokens"], 10000)
        self.assertGreater(meta["val_tokens"], 0)
        self.assertGreater(meta["docs"]["kept"], 300)

    def test_loss_went_down(self):
        self.assertLess(self.best, 2.0)  # untrained is ln(512) ~ 6.2

    def test_learns_pattern(self):
        out = self.c.complete("def compute_total(value, count):\n    total = value + ")
        self.assertEqual(out, "count")

    def test_token_healing_no_double_space(self):
        out = self.c.complete("import ")
        self.assertFalse(out.startswith(" "), repr(out))
        self.assertIn(out.strip(), ("os", "sys"))

    def test_heal_mask_includes_original(self):
        tok = CodeTokenizer.load(self.tok_path)
        ids = tok.encode("    return")
        b = tok.token_bytes[ids[-1]]
        mask = self.c._heal_mask(b)
        self.assertTrue(mask[ids[-1]])
        for i in torch.nonzero(mask).flatten().tolist():
            t = tok.token_bytes[i]
            self.assertTrue(t and (t.startswith(b) or b.startswith(t)), t)

    def test_heal_mask_allows_shorter_indent(self):
        # "\n" + 8 spaces at the end of a prompt is one token, but before code the tokenizer
        # splits it as "\n" + 7 spaces and " word", so the shorter token must be allowed.
        tok = CodeTokenizer.load(self.tok_path)
        end = tok.token_bytes[tok.encode("x = 1\n        ")[-1]]
        shorter = [i for i, t in enumerate(tok.token_bytes) if t and t != end and end.startswith(t)]
        self.assertTrue(shorter)
        mask = self.c._heal_mask(end)
        self.assertTrue(all(mask[i] for i in shorter))

    def test_completion_after_indent(self):
        out = self.c.complete("def compute_total(value, count):\n    total = value + count\n    ")
        self.assertTrue(out and not out[0].isspace(), repr(out))

    def test_fim(self):
        out = self.c.complete("import os\nimport ", suffix="\n\ndef compute_total(value, count):\n")
        self.assertEqual(out, "sys")

    def test_fim_prompt_layout(self):
        seen = {}
        real = self.c.model.forward

        def spy(idx, *a, **k):
            seen.setdefault("prompt", idx[0].tolist())
            return real(idx, *a, **k)

        self.c.model.forward = spy
        try:
            self.c.complete("x = 1\ny = ", suffix="\nprint(y)\n")
        finally:
            del self.c.model.forward
        tok, p = self.c.tok, seen["prompt"]
        self.assertEqual(p[0], tok.fim_suffix_id)  # suffix, prefix, middle: same order as prepare.py
        self.assertEqual(p[-1], tok.fim_middle_id)
        self.assertLess(p.index(tok.fim_suffix_id), p.index(tok.fim_prefix_id))

    def test_block_stop(self):
        out = self.c.complete("def compute_total(value, count):\n", stop="block")
        self.assertNotIn("\n\n", out)
        self.assertTrue(out.startswith("    "), repr(out))

    def test_long_prompt_and_empty(self):
        self.c.complete("x = 1\n" * 400)
        self.c.complete("")


if __name__ == "__main__":
    unittest.main()
