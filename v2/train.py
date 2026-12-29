"""Train a v2 model on token files made by v2.prepare.

    python -m v2.train --name python                      # ~20M param "small" model
    python -m v2.train --name python --preset base --compile
    python -m v2.train --name python --resume             # continue an interrupted run

Writes models/v2/<name>.pt (best validation loss, weights only, what Completer loads)
and models/v2/<name>.resume.pt (latest state with optimizer, for --resume).
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .model import PRESETS, CodeGPT, ModelConfig, pick_device, save_checkpoint


def load_tokens(path):
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(data, batch_size, seq_len, device, generator=None):
    ix = torch.randint(len(data) - seq_len - 1, (batch_size,), generator=generator)
    x = torch.stack([torch.from_numpy(data[i:i + seq_len].astype(np.int64)) for i in ix.tolist()])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + seq_len].astype(np.int64)) for i in ix.tolist()])
    if device == "cuda":
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x.to(device), y.to(device)


def lr_at(step, max_steps, lr, min_lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return min_lr + (lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def autocast_context(device, amp):
    if amp == "off":
        return nullcontext(), None
    if amp == "auto":
        if device == "cuda":
            amp = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
        else:
            return nullcontext(), None  # fp32 on MPS/CPU: safest default
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    dev_type = "cuda" if device.startswith("cuda") else device
    return torch.autocast(device_type=dev_type, dtype=dtype), dtype


@torch.no_grad()
def evaluate(model, data, args, device, ctx):
    model.eval()
    g = torch.Generator().manual_seed(1234)  # same batches every eval, so numbers are comparable
    losses = []
    for _ in range(args.eval_iters):
        x, y = get_batch(data, args.batch_size, model.cfg.seq_len, device, g)
        with ctx:
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data-dir", help="default data/v2/<name>")
    ap.add_argument("--out", help="default models/v2/<name>.pt")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="small")
    ap.add_argument("--seq-len", type=int, help="override the preset's context length")
    ap.add_argument("--dropout", type=float, default=0.0, help="try 0.1 if val loss rises while train loss falls")
    ap.add_argument("--batch-size", type=int, default=16, help="lower it if memory runs out; raise --grad-accum to match")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--epochs", type=float, default=2.0, help="passes over the train tokens (if no --max-steps)")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-iters", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--device")
    ap.add_argument("--amp", choices=["auto", "off", "bf16", "fp16"], default="auto")
    ap.add_argument("--compile", action="store_true", help="torch.compile (CUDA only; faster after warmup)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    data_dir = Path(args.data_dir or f"data/v2/{args.name}")
    meta = json.loads((data_dir / "meta.json").read_text())
    train_data, val_data = load_tokens(data_dir / "train.bin"), load_tokens(data_dir / "val.bin")
    out = Path(args.out or f"models/v2/{args.name}.pt")
    resume_path = out.with_suffix(".resume.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    gi = out.parent / ".gitignore"
    if not gi.exists():
        gi.write_text("*.resume.pt\n")  # resume files hold optimizer state (3x model size)

    # Vocab padded to a multiple of 64 for faster matmuls; extra ids are never produced.
    vocab = (meta["vocab_size"] + 63) // 64 * 64
    cfg = ModelConfig(vocab_size=vocab, dropout=args.dropout, **PRESETS[args.preset])
    if args.seq_len:
        cfg.seq_len = args.seq_len
    if len(val_data) <= cfg.seq_len + 1:
        print("Warning: val set is smaller than one window; validating on train data")
        val_data = train_data

    start_step, best_val = 0, float("inf")
    resume = torch.load(resume_path, map_location="cpu", weights_only=False) if args.resume and resume_path.exists() else None
    if resume:
        cfg = ModelConfig(**resume["config"])
    model = CodeGPT(cfg).to(device)
    opt = model.optimizer(args.lr, args.weight_decay, device=device)
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        start_step, best_val = resume["step"], resume["best_val"]
        print(f"Resumed from {resume_path} at step {start_step} (best val {best_val:.4f})")
    elif args.resume:
        print(f"No {resume_path} found; starting fresh")

    tokens_per_step = args.batch_size * args.grad_accum * cfg.seq_len
    max_steps = args.max_steps or max(1, math.ceil(args.epochs * len(train_data) / tokens_per_step))
    min_lr = args.lr * args.min_lr_ratio
    ctx, amp_dtype = autocast_context(device, args.amp)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16 and device == "cuda"))
    train_model = torch.compile(model) if args.compile else model

    print(f"Device {device} | amp {amp_dtype} | {model.num_params() / 1e6:.1f}M params | {asdict(cfg)}")
    print(f"Train {len(train_data) / 1e6:.1f}M tokens, val {len(val_data) / 1e6:.2f}M | "
          f"{tokens_per_step} tokens/step | {max_steps} steps (~{max_steps * tokens_per_step / len(train_data):.2f} epochs)")

    def save_resume(step):
        torch.save({"config": asdict(cfg), "model": model.state_dict(), "optimizer": opt.state_dict(),
                    "step": step, "best_val": best_val, "args": vars(args)}, resume_path)

    model.train()
    t0, tokens_seen = time.time(), 0
    for step in range(start_step, max_steps):
        lr = lr_at(step, max_steps, args.lr, min_lr, args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % args.eval_every == 0 and step > start_step:
            val = evaluate(model, val_data, args, device, ctx)
            tag = ""
            if val < best_val:
                best_val = val
                save_checkpoint(out, model, meta["tokenizer"], step=step, val_loss=val, data=meta["name"])
                tag = " | saved best"
            print(f"step {step} | val loss {val:.4f} (ppl {math.exp(val):.2f}){tag}")
            save_resume(step)

        loss_sum = 0.0
        for _ in range(args.grad_accum):
            x, y = get_batch(train_data, args.batch_size, cfg.seq_len, device)
            with ctx:
                _, loss = train_model(x, y)
            scaler.scale(loss / args.grad_accum).backward()
            loss_sum += loss.item() / args.grad_accum
        scaler.unscale_(opt)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        tokens_seen += tokens_per_step

        if (step + 1) % args.log_every == 0:
            dt = time.time() - t0
            eta = (max_steps - step - 1) * dt / max(1, step + 1 - start_step)
            print(f"step {step + 1}/{max_steps} | loss {loss_sum:.4f} | lr {lr:.2e} | gnorm {grad_norm:.2f} "
                  f"| {tokens_seen / dt:,.0f} tok/s | eta {eta / 60:.1f} min")

    val = evaluate(model, val_data, args, device, ctx)
    print(f"final | val loss {val:.4f} (ppl {math.exp(val):.2f})")
    if val < best_val:
        best_val = val
        save_checkpoint(out, model, meta["tokenizer"], step=max_steps, val_loss=val, data=meta["name"])
    save_resume(max_steps)
    print(f"Best val loss {best_val:.4f} -> {out} | {(time.time() - t0) / 3600:.2f} h")
    return best_val


if __name__ == "__main__":
    main()
