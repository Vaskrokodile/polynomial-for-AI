"""End-to-end Pre-LN RoPE + SwiGLU Transformer LM benchmark (~122M params) on RTX 3060."""

from __future__ import annotations

import gc
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flashfactor import (
    FlashFactorLinear,
    FlashFactorOptimizer,
    MonarchOptimizer,
    replace_linear_with_flashfactor,
    replace_linear_with_monarch,
)


# ---------------------------------------------------------------------------
# Deterministic Structured Grammar + Associative Recall + Arithmetic Corpus
# ---------------------------------------------------------------------------

def build_vocab() -> Tuple[Dict[str, int], int]:
    tokens = [
        "<pad>", "<bos>", "<eos>", ";", ":", "=", "?", "->", "(", ")", "[", "]",
        "+", "-", "*", "ADD", "SUB", "MUL", "EQ", "NEQ", "IF", "THEN", "ELSE",
        "MEM", "GET", "SET", "RULE", "END",
    ]
    for i in range(10):
        tokens.append(str(i))
    for i in range(64):
        tokens.append(f"K{i}")
    for i in range(64):
        tokens.append(f"V{i}")
    for i in range(64):
        tokens.append(f"W{i}")
    # Pad vocab cleanly to 256 (multiple of 64 for Tensor Cores)
    while len(tokens) < 256:
        tokens.append(f"T{len(tokens)}")
    stoi = {t: idx for idx, t in enumerate(tokens)}
    return stoi, len(tokens)


def generate_corpus_tensor(
    stoi: Dict[str, int], total_tokens: int = 1_200_000, seed: int = 1337
) -> torch.Tensor:
    rng = random.Random(seed)
    buf: List[int] = []
    bos = stoi["<bos>"]
    eos = stoi["<eos>"]

    while len(buf) < total_tokens:
        task = rng.randint(0, 2)
        seq = [bos]
        if task == 0:
            # Associative key-value memory block + multi-query recall
            n_pairs = rng.randint(4, 10)
            keys = rng.sample(range(64), n_pairs)
            vals = [rng.randint(0, 63) for _ in range(n_pairs)]
            seq.append(stoi["MEM"])
            seq.append(stoi["["])
            for k, v in zip(keys, vals):
                seq.extend([stoi[f"K{k}"], stoi[":"], stoi[f"V{v}"], stoi[";"]])
            seq.append(stoi["]"])
            for _ in range(rng.randint(2, 4)):
                q_idx = rng.randrange(n_pairs)
                seq.extend([stoi["GET"], stoi[f"K{keys[q_idx]}"], stoi["->"], stoi[f"V{vals[q_idx]}"], stoi[";"]])
        elif task == 1:
            # Modular arithmetic expressions (mod 10) + nested parens
            a, b, c = rng.randint(0, 9), rng.randint(0, 9), rng.randint(0, 9)
            op1 = rng.choice(["+", "-", "*"])
            op2 = rng.choice(["+", "-"])
            v1 = (a + b) % 10 if op1 == "+" else ((a - b) % 10 if op1 == "-" else (a * b) % 10)
            v2 = (v1 + c) % 10 if op2 == "+" else (v1 - c) % 10
            seq.extend([
                stoi["("], stoi["("], stoi[str(a)], stoi[op1], stoi[str(b)], stoi[")"],
                stoi[op2], stoi[str(c)], stoi[")"], stoi["="], stoi[str(v2)],
            ])
        else:
            # Compositional rule chain: RULE W_i -> W_j -> W_k
            start = rng.randint(0, 63)
            step1 = (start * 3 + 7) % 64
            step2 = (step1 * 5 + 11) % 64
            cond = 1 if (start % 2 == 0) else 0
            out = step1 if cond else step2
            seq.extend([
                stoi["RULE"], stoi[f"W{start}"], stoi["->"], stoi[f"W{step1}"], stoi["->"], stoi[f"W{step2}"],
                stoi["IF"], stoi[str(cond)], stoi["THEN"], stoi[f"W{out}"], stoi["END"],
            ])
        seq.append(eos)
        buf.extend(seq)

    return torch.tensor(buf[:total_tokens], dtype=torch.long)


# ---------------------------------------------------------------------------
# Pre-LN RoPE + RMSNorm + SwiGLU Transformer LM
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        normed = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(y)


class SwiGLUMLP(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class MiniLlamaLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_model: int = 1280,
        n_layers: int = 6,
        n_heads: int = 16,
        d_ff: int = 3584,
        max_seq_len: int = 256,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        head_dim = d_model // n_heads
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        pos = torch.arange(max_seq_len).float()
        freqs = torch.outer(pos, inv_freq)
        self.register_buffer("cos_cache", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cache", freqs.sin()[None, None, :, :], persistent=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx)
        cos = self.cos_cache[:, :, :T, :].to(dtype=x.dtype)
        sin = self.sin_cache[:, :, :T, :].to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x, cos, sin)
        logits = self.lm_head(self.norm_f(x))
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))


# ---------------------------------------------------------------------------
# LoRA Baseline Wrapper
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float = 128.0) -> None:
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.scale = alpha / rank
        self.base = nn.Parameter(linear.weight.detach().to(torch.bfloat16), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(rank, self.in_features, device=linear.weight.device) * (1.0 / math.sqrt(self.in_features)))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, device=linear.weight.device))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bf = x.to(torch.bfloat16)
        base_out = F.linear(x_bf, self.base)
        lora_out = F.linear(F.linear(x_bf, self.lora_A.to(torch.bfloat16)), self.lora_B.to(torch.bfloat16))
        return base_out + lora_out * self.scale


def apply_lora(model: nn.Module, rank: int) -> None:
    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear) and "lm_head" not in name and min(child.weight.shape) >= 2 * rank:
            setattr(model, name, LoRALinear(child, rank=rank, alpha=2.0 * rank))
        else:
            apply_lora(child, rank=rank)


# ---------------------------------------------------------------------------
# Training Runner
# ---------------------------------------------------------------------------

def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def cosine_lr(base_lr: float, step: int, total_steps: int, warmup: int = 15) -> float:
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def get_batch(corpus: torch.Tensor, step: int, batch_size: int, seq_len: int, dev: torch.device):
    stride = batch_size * seq_len
    n_chunks = (len(corpus) - seq_len - 1) // stride
    start = ((step % max(1, n_chunks)) * stride)
    x = torch.stack([corpus[start + i * seq_len : start + (i + 1) * seq_len] for i in range(batch_size)])
    y = torch.stack([corpus[start + i * seq_len + 1 : start + (i + 1) * seq_len + 1] for i in range(batch_size)])
    return x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)


def run_benchmark(
    method: str,
    corpus: torch.Tensor,
    dev: torch.device,
    steps: int = 240,
    batch_size: int = 16,
    seq_len: int = 256,
    rank: int = 64,
    gap: int = 50,
) -> Dict:
    clear_cuda()
    torch.manual_seed(42)
    model = MiniLlamaLM().to(dev)
    total_params = sum(p.numel() for p in model.parameters())

    if method == "Dense AMP+AdamW":
        base_lr = 1.2e-3
        opt = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01, fused=True)
    elif method == "LoRA (r=64)":
        base_lr = 2.0e-3
        apply_lora(model, rank=rank)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=base_lr, weight_decay=0.01, fused=True)
    elif method == "Standard GaLore":
        base_lr = 1.5e-3
        galore_linears = []
        other_params = []
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear) and "lm_head" not in name and min(mod.weight.shape) >= 2 * rank:
                galore_linears.append(mod)
            elif isinstance(mod, (nn.Linear, nn.Embedding, RMSNorm)):
                for p in mod.parameters(recurse=False):
                    other_params.append(p)
        other_opt = torch.optim.AdamW(other_params, lr=base_lr, weight_decay=0.01, fused=True)
        g_state = {}
        for m in galore_linears:
            out_f, in_f = m.weight.shape
            side = "left" if out_f <= in_f else "right"
            p_shape = (out_f, rank) if side == "left" else (in_f, rank)
            r_shape = (rank, in_f) if side == "left" else (out_f, rank)
            g_state[m] = {
                "side": side,
                "P": torch.linalg.qr(torch.randn(*p_shape, device=dev))[0],
                "m": torch.zeros(*r_shape, device=dev),
                "v": torch.zeros(*r_shape, device=dev),
            }
    elif method == "FlashFactor-v2-Adam":
        base_lr = 1.5e-3
        replace_linear_with_flashfactor(
            model,
            rank=rank,
            compute_dtype=torch.bfloat16,
            lazy_merge=True,
            n_power_iters=2,
            spectral_sort=True,
            refresh_sample_ratio=0.5,
        )
        opt = FlashFactorOptimizer(
            model,
            lr=base_lr,
            mode="adam",
            cautious=True,
            update_proj_gap=gap,
            weight_decay=0.01,
        )
    elif method == "FF-v3-DirectBF16":
        base_lr = 1.5e-3
        replace_linear_with_flashfactor(
            model,
            rank=rank,
            compute_dtype=torch.bfloat16,
            direct_bf16=True,
            n_power_iters=2,
            spectral_sort=True,
            refresh_sample_ratio=0.5,
            grad_sample_ratio=0.5,
        )
        opt = FlashFactorOptimizer(
            model,
            lr=base_lr,
            mode="adam",
            cautious=True,
            update_proj_gap=gap,
            weight_decay=0.01,
        )
    elif method == "FF-v3-Monarch-Adam":
        base_lr = 1.5e-3
        replace_linear_with_monarch(model, min_dim=512, compute_dtype=torch.bfloat16)
        opt = MonarchOptimizer(model, lr=base_lr, mode="cautious_adam", weight_decay=0.01)
    elif method == "FF-v3-Monarch-Polar":
        base_lr = 1.5e-3
        replace_linear_with_monarch(model, min_dim=512, compute_dtype=torch.bfloat16)
        opt = MonarchOptimizer(model, lr=base_lr, mode="polar_adam", weight_decay=0.01)
    elif method == "FF-v3-CrossLayerMon":
        base_lr = 1.5e-3
        replace_linear_with_monarch(
            model, min_dim=512, compute_dtype=torch.bfloat16, shared_bridge_rank=64
        )
        opt = MonarchOptimizer(model, lr=base_lr, mode="cautious_adam", weight_decay=0.01)
    else:
        raise ValueError(method)

    history: List[Tuple[int, float, float]] = []
    warmup_steps = 5
    t0 = None

    for step in range(steps):
        if step == warmup_steps:
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        x, y = get_batch(corpus, step, batch_size, seq_len, dev)
        lr_now = cosine_lr(base_lr, step, steps)

        if method in ("Dense AMP+AdamW", "LoRA (r=64)"):
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        elif method == "Standard GaLore":
            for pg in other_opt.param_groups:
                pg["lr"] = lr_now
            other_opt.zero_grad(set_to_none=True)
            for m in galore_linears:
                m.weight.grad = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            other_opt.step()
            with torch.no_grad():
                do_svd = (step % gap == 0)
                bc1 = 1.0 - 0.9 ** (step + 1)
                bc2 = 1.0 - 0.999 ** (step + 1)
                for m in galore_linears:
                    g = m.weight.grad.float()
                    st = g_state[m]
                    if do_svd:
                        U, _, Vt = torch.linalg.svd(g, full_matrices=False)
                        st["P"] = U[:, :rank].contiguous() if st["side"] == "left" else Vt[:rank, :].T.contiguous()
                    P = st["P"]
                    R = (P.T @ g) if st["side"] == "left" else (g @ P)
                    m.weight.mul_(1.0 - lr_now * 0.01)
                    st["m"].mul_(0.9).add_(R, alpha=0.1)
                    st["v"].mul_(0.999).addcmul_(R, R, value=0.001)
                    delta = (st["m"] / bc1) / ((st["v"] / bc2).sqrt() + 1e-8)
                    if st["side"] == "left":
                        m.weight.addmm_(P, delta, beta=1.0, alpha=-lr_now)
                    else:
                        m.weight.addmm_(delta, P.T, beta=1.0, alpha=-lr_now)
                    m.weight.grad = None
        else:
            opt.set_lr(lr_now)
            opt.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(x, y)
            loss.backward()
            opt.step()

        if step >= warmup_steps and ((step + 1) % 40 == 0 or step == steps - 1 or step == warmup_steps):
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            history.append((step + 1, elapsed, float(loss.item())))

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    timed_tokens = (steps - warmup_steps) * batch_size * seq_len
    tok_per_sec = timed_tokens / total_time
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    out = {
        "method": method,
        "params_M": total_params / 1e6,
        "wall_sec": total_time,
        "ms_per_step": (total_time / (steps - warmup_steps)) * 1000.0,
        "tok_per_sec": tok_per_sec,
        "peak_mb": peak_mb,
        "final_loss": float(loss.item()),
        "history": history,
    }
    del model
    clear_cuda()
    return out


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    stoi, vocab = build_vocab()
    corpus = generate_corpus_tensor(stoi)
    print(f"GPU: {torch.cuda.get_device_name(0)} | Corpus tokens: {len(corpus):,} | Vocab: {vocab}")

    methods = [
        "Dense AMP+AdamW",
        "LoRA (r=64)",
        "Standard GaLore",
        "FlashFactor-v2-Adam",
        "FF-v3-DirectBF16",
        "FF-v3-Monarch-Adam",
        "FF-v3-Monarch-Polar",
        "FF-v3-CrossLayerMon",
    ]
    results = []
    for m in methods:
        print(f"Running {m}...")
        res = run_benchmark(m, corpus, dev)
        results.append(res)
        print(
            f"  -> {res['ms_per_step']:.2f} ms/step | {res['tok_per_sec']:,.0f} tok/s | "
            f"Peak VRAM: {res['peak_mb']:.1f} MB | Final Loss: {res['final_loss']:.4f}"
        )

    base = results[0]
    print("\n=== SUMMARY TABLE (MiniLlama ~122M, seq=256, batch=16, r=64, T=50) ===")
    hdr = f"{'Method':<20} | {'ms/step':>8} | {'Speedup':>8} | {'tok/s':>9} | {'VRAM(MB)':>9} | {'VRAM Saved':>10} | {'Final Loss':>10}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        sp = base["ms_per_step"] / r["ms_per_step"]
        vs = (1.0 - r["peak_mb"] / base["peak_mb"]) * 100.0
        print(
            f"{r['method']:<20} | {r['ms_per_step']:>8.2f} | {sp:>7.2f}x | {r['tok_per_sec']:>9,.0f} | "
            f"{r['peak_mb']:>9.1f} | {vs:>9.1f}% | {r['final_loss']:>10.4f}"
        )

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved summary JSON to {out_path}")


if __name__ == "__main__":
    main()
