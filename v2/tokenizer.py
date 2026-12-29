"""Byte-level BPE tokenizer with the special tokens v2 needs (end of file, fill-in-the-middle)."""

from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"
FIM_PREFIX = "<|fim_prefix|>"
FIM_SUFFIX = "<|fim_suffix|>"
FIM_MIDDLE = "<|fim_middle|>"
PAD = "<|pad|>"
SPECIAL_TOKENS = [EOT, FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE, PAD]


@lru_cache(maxsize=1)
def _byte_decoder():
    """Inverse of GPT-2's bytes_to_unicode: maps each byte-level character back to its byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class CodeTokenizer:
    def __init__(self, tok: Tokenizer):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        ids = {t: tok.token_to_id(t) for t in SPECIAL_TOKENS}
        missing = [t for t, i in ids.items() if i is None]
        if missing:
            raise ValueError(f"Tokenizer is missing special tokens {missing}; it is not a v2 tokenizer")
        self.eot_id = ids[EOT]
        self.fim_prefix_id = ids[FIM_PREFIX]
        self.fim_suffix_id = ids[FIM_SUFFIX]
        self.fim_middle_id = ids[FIM_MIDDLE]
        self.pad_id = ids[PAD]
        self.special_ids = set(ids.values())
        self._token_bytes = None

    @classmethod
    def train(cls, texts, vocab_size=16384, min_frequency=2):
        tok = Tokenizer(models.BPE())
        # use_regex keeps GPT-2's split rules; runs of whitespace (indentation) become their own pieces.
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        tok.train_from_iterator(texts, trainer=trainer)
        return cls(tok)

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.tok.save(str(path))

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.tok.encode_batch(texts, add_special_tokens=False)]

    @property
    def token_bytes(self):
        """Raw bytes of every token id (empty for special tokens). Used for decoding and token healing."""
        if self._token_bytes is None:
            dec = _byte_decoder()
            out = []
            for i in range(self.vocab_size):
                if i in self.special_ids:
                    out.append(b"")
                else:
                    out.append(bytes(dec[c] for c in self.tok.id_to_token(i)))
            self._token_bytes = out
        return self._token_bytes

    def decode(self, ids):
        tb = self.token_bytes
        return b"".join(tb[i] for i in ids if i < len(tb)).decode("utf-8", errors="replace")
