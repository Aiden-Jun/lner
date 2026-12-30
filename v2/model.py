"""Decoder-only transformer: RoPE, RMSNorm, SwiGLU, tied embeddings, flash attention, KV cache."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    seq_len: int = 512
    n_layers: int = 8
    n_heads: int = 6
    d_model: int = 384
    d_ff: int = 1024
    dropout: float = 0.0
    rope_base: float = 10000.0
    norm_eps: float = 1e-5


PRESETS = {
    # For tests and quick experiments.
    "tiny": dict(seq_len=128, n_layers=2, n_heads=4, d_model=128, d_ff=384),
    # ~20M params. Trains on one consumer GPU in hours; fast enough for keystroke completion.
    "small": dict(seq_len=512, n_layers=8, n_heads=6, d_model=384, d_ff=1024),
    # ~45M params. Worth it only with a few GB of code.
    "base": dict(seq_len=768, n_layers=10, n_heads=8, d_model=512, d_ff=1408),
}


def pick_device(name=None):
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def rope_tables(seq_len, head_dim, base):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len).float(), inv)  # (T, head_dim/2)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); cos/sin: (T, D/2)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class KVCache:
    def __init__(self, batch, n_heads, max_len, head_dim, device, dtype):
        self.k = torch.zeros(batch, n_heads, max_len, head_dim, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, cache=None, pos=0):
        B, T, C = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            cache.k[:, :, pos:pos + T] = k
            cache.v[:, :, pos:pos + T] = v
            k, v = cache.k[:, :, :pos + T], cache.v[:, :, :pos + T]
        if pos == 0:
            causal = T > 1
        elif T == 1:
            causal = False  # one new token attends to everything cached
        else:
            raise ValueError("multi-token steps are only supported from position 0")
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=causal, dropout_p=self.dropout if self.training else 0.0
        )
        return self.proj(y.transpose(1, 2).reshape(B, T, C))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.norm2 = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, cache=None, pos=0):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, cache, pos))
        return x + self.drop(self.mlp(self.norm2(x)))


class CodeGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # tied: saves vocab*d params, helps small models

        cos, sin = rope_tables(cfg.seq_len, cfg.d_model // cfg.n_heads, cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init)
        resid_std = 0.02 / math.sqrt(2 * cfg.n_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.down.weight"):
                nn.init.normal_(p, mean=0.0, std=resid_std)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def new_caches(self, batch, device, dtype=torch.float32):
        hd = self.cfg.d_model // self.cfg.n_heads
        return [KVCache(batch, self.cfg.n_heads, self.cfg.seq_len, hd, device, dtype) for _ in self.blocks]

    def forward(self, idx, targets=None, caches=None, pos=0, last_only=False):
        B, T = idx.shape
        if pos + T > self.cfg.seq_len:
            raise ValueError(f"sequence of {pos + T} tokens exceeds context of {self.cfg.seq_len}")
        cos, sin = self.rope_cos[pos:pos + T], self.rope_sin[pos:pos + T]
        x = self.drop(self.tok_emb(idx))
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin, caches[i] if caches is not None else None, pos)
        x = self.norm(x)
        if targets is None:
            return self.head(x[:, -1:] if last_only else x), None
        logits = self.head(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss

    def optimizer(self, lr, weight_decay, betas=(0.9, 0.95), device="cpu"):
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
        kwargs = {"fused": True} if device == "cuda" else {}
        return torch.optim.AdamW(groups, lr=lr, betas=betas, **kwargs)


def save_checkpoint(path, model, tokenizer_path, **extra):
    """Weights for inference, stored as fp16 (loading converts them back). Tensors the model shares,
    like the tied embedding and output layer, are stored once. Resuming training uses its own file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    state, seen = {}, {}
    for k, v in model.state_dict().items():
        key = (v.data_ptr(), v.shape)
        if key not in seen:
            seen[key] = v.detach().half().cpu() if v.is_floating_point() else v.cpu()
        state[k] = seen[key]
    torch.save({"version": 2, "config": asdict(model.cfg), "model": state,
                "tokenizer": str(tokenizer_path), **extra}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("version") != 2:
        raise ValueError(f"{path} is not a v2 checkpoint")
    model = CodeGPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt
