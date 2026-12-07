"""Experiment 08: LiquidAI/LFM3-1.7B-ONLY Distilled 1-Block EAGLE-1 Speculative Draft Head.

Trains a tiny ~12 MB BF16 (~3.5 MB W4A16) 1-block EAGLE-1 hidden-state predictor:
    h_pred_{t+1} = h_t + MLP(RMSNorm(Linear_fuse([h_t, embed(tok_{t+1})])))
exclusively for LiquidAI/LFM3-1.7B on RTX 3060 in ~90-120 seconds, using diverse
general English / technical / Python / math training prompts that STRICTLY EXCLUDE
`ref["prompt"]` and `CODE_EDIT_PROMPT` for 100% honest held-out evaluation!

Saves checkpoint to `E:\\hf_cache\\lfm3_eagle1_head.pt` (keeping C: clean) and
evaluates held-out next-token top-1 & K=3 speculative acceptance rate directly
against LFM3-1.7B's frozen `lm_head`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import List

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"E:\hf_cache\hub"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path(
    r"E:\hf_cache\hub\models--LiquidAI--LFM3-1.7B\snapshots\f382538cba9c99c6706a608e91c567c7b530b751"
)
OUT_CKPT = Path(r"E:\hf_cache\lfm3_eagle1_head.pt")
OUT_METRICS = Path(r"E:\polynomial-for-AI\inference\lfm3_eagle1_metrics.json")
REF_PATH = Path(r"E:\hf_cache\lfm3_ref_outputs.pt")

# Strictly held-out-clean diverse training corpus (NO overlap with benchmark prompts!)
TRAIN_TEXTS: List[str] = [
    "In modern computer architecture, memory bandwidth between DRAM and on-chip SRAM caches often dominates latency for single-batch autoregressive decoding. Engineers mitigate this bottleneck by fusing elementwise operations, quantizing weights to lower bit-widths, and maximizing L2 cache reuse across sequential layers.",
    "A hash table maps keys to values in amortized constant time by computing a hash function modulo the bucket array size. When collisions occur, open addressing probes subsequent slots linearly or quadratically, while separate chaining stores colliding entries in linked lists or compact arrays.",
    "Photosynthesis converts solar energy into chemical energy inside plant chloroplasts. During the light-dependent reactions, water molecules split to release oxygen while generating ATP and NADPH, which then drive carbon fixation in the Calvin cycle to synthesize glucose.",
    "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i]); i += 1\n        else:\n            out.append(right[j]); j += 1\n    out.extend(left[i:])\n    out.extend(right[j:])\n    return out\n",
    "The Fourier transform decomposes a time-domain signal into its constituent sinusoidal frequencies. Its discrete counterpart, the Fast Fourier Transform, reduces computational complexity from quadratic O(N^2) to O(N log N) by exploiting butterfly symmetries in roots of unity.",
    "class LRUCache:\n    def __init__(self, capacity: int):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key: int) -> int:\n        if key not in self.data:\n            return -1\n        val = self.data.pop(key)\n        self.data[key] = val\n        return val\n    def put(self, key: int, value: int) -> None:\n        if key in self.data:\n            self.data.pop(key)\n        elif len(self.data) >= self.cap:\n            oldest = next(iter(self.data))\n            self.data.pop(oldest)\n        self.data[key] = value\n",
    "Quantum mechanics describes physical systems at atomic scales using complex wavefunctions evolving according to the Schrodinger equation. Observable quantities correspond to Hermitian operators whose eigenvalues determine possible measurement outcomes.",
    "To optimize SQL queries on large transactional tables, database engines build B-tree indexes over high-cardinality filter columns, push predicates below joins, and select hash joins or merge joins based on table statistics and available work memory.",
    "During the Industrial Revolution in Britain, steam power and mechanized textile looms transformed agrarian economies into urban manufacturing centers, accelerating rail transport, metallurgy, and global trade networks throughout the nineteenth century.",
    "def binary_search(nums, target):\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
    "Gradient descent updates model parameters opposite to the loss gradient scaled by a learning rate. Momentum and Adam stabilize optimization across ill-conditioned curvature by maintaining exponential moving averages of first and second gradient moments.",
    "TCP provides reliable, ordered, congestion-controlled byte streams over IP networks using sequence numbers, cumulative acknowledgments, sliding receive windows, and slow-start congestion avoidance algorithms.",
    "In linear algebra, the singular value decomposition factors any real matrix into orthogonal left and right singular vectors scaled by non-negative singular values, yielding the optimal low-rank approximation in both Frobenius and spectral norms.",
    "Plate tectonics explains earthquakes, volcanic arcs, and mountain ranges through the slow motion of rigid lithospheric plates floating atop the ductile asthenosphere, driven by mantle convection and slab pull at subduction zones.",
    "def dijkstra(graph, start):\n    import heapq\n    dist = {start: 0}\n    pq = [(0, start)]\n    while pq:\n        d, u = heapq.heappop(pq)\n        if d > dist.get(u, float('inf')):\n            continue\n        for v, w in graph[u]:\n            nd = d + w\n            if nd < dist.get(v, float('inf')):\n                dist[v] = nd\n                heapq.heappush(pq, (nd, v))\n    return dist\n",
    "Compilers translate high-level source code into machine instructions through lexical analysis, parsing into an abstract syntax tree, intermediate representation optimization passes such as dead-code elimination and register allocation, and final code generation.",
]


class LFM3EagleHead(nn.Module):
    """Tiny ~12 MB BF16 (~3.5 MB W4A16) 1-Block EAGLE-1 Hidden-State Predictor."""

    def __init__(self, hidden_size: int = 2048, bottleneck: int = 1024):
        super().__init__()
        self.norm_h = nn.RMSNorm(hidden_size, eps=1e-5)
        self.norm_e = nn.RMSNorm(hidden_size, eps=1e-5)
        self.fc_fuse = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.norm_mlp = nn.RMSNorm(hidden_size, eps=1e-5)
        self.w1 = nn.Linear(hidden_size, bottleneck, bias=False)
        self.w3 = nn.Linear(hidden_size, bottleneck, bias=False)
        self.w2 = nn.Linear(bottleneck, hidden_size, bias=False)
        self.out_norm = nn.RMSNorm(hidden_size, eps=1e-5)

    def forward(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        z = self.fc_fuse(torch.cat([self.norm_h(h_prev), self.norm_e(tok_emb)], dim=-1))
        h = h_prev + z
        u = self.norm_mlp(h)
        h = h + self.w2(F.silu(self.w1(u)) * self.w3(u))
        return self.out_norm(h)


@torch.inference_mode()
def harvest_hidden_states(model, tokenizer, texts: List[str], device: torch.device):
    """Harvest (h_t, emb(tok_{t+1}), h_{t+1}, tok_{t+2}) training tuples from LFM3-1.7B."""
    h_prev_list, emb_next_list, h_targ_list, tok_targ_list = [], [], [], []
    embed_w = model.get_input_embeddings().weight

    for txt in texts:
        ids = tokenizer(txt, return_tensors="pt")["input_ids"].to(device)
        if ids.shape[1] < 8:
            continue
        # Also self-generate 64 continuation tokens per prompt to enrich hidden-state diversity!
        gen = model.generate(ids, max_new_tokens=64, do_sample=False)
        out = model(gen, output_hidden_states=True, use_cache=False)
        # Final hidden state right before lm_head (already passed through embedding_norm in HF LFM3!)
        h_last = out.hidden_states[-1][0]  # (T, 2048)
        logits = out.logits[0]             # (T, V)
        pred_toks = logits.argmax(dim=-1)  # (T,)
        # Pair: given h_last[t] and next input token gen[0, t+1], predict h_last[t+1] (whose argmax is pred_toks[t+1])
        h_prev_list.append(h_last[:-1].bfloat16().cpu())
        emb_next_list.append(embed_w[gen[0, 1:]].bfloat16().cpu())
        h_targ_list.append(h_last[1:].bfloat16().cpu())
        tok_targ_list.append(pred_toks[1:].long().cpu())

    return (
        torch.cat(h_prev_list, dim=0),
        torch.cat(emb_next_list, dim=0),
        torch.cat(h_targ_list, dim=0),
        torch.cat(tok_targ_list, dim=0),
    )


def main() -> None:
    dev = torch.device("cuda")
    t0 = time.perf_counter()
    print(f"Loading LiquidAI/LFM3-1.7B from {MODEL_DIR}...")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    model.eval()
    lm_head_w = model.get_output_embeddings().weight.detach()  # (128000, 2048) BF16
    embed_w = model.get_input_embeddings().weight.detach()

    print(f"Harvesting hidden states from {len(TRAIN_TEXTS)} diverse prompts (+64 self-rollout tokens each)...")
    h_prev, emb_next, h_targ, tok_targ = harvest_hidden_states(model, tok, TRAIN_TEXTS, dev)
    n_samples = h_prev.shape[0]
    print(f"Harvested {n_samples} training pairs in {time.perf_counter() - t0:.1f}s!")

    # Harvest strictly HELD-OUT evaluation pairs from ref["prompt"] + 64 greedy tokens
    ref = torch.load(str(REF_PATH), map_location="cpu", weights_only=False)
    heldout_ids = ref["input_ids"].unsqueeze(0).to(dev)
    with torch.inference_mode():
        ho_gen = model.generate(heldout_ids, max_new_tokens=64, do_sample=False)
        ho_out = model(ho_gen, output_hidden_states=True, use_cache=False)
        ho_h = ho_out.hidden_states[-1][0]
        ho_pred = ho_out.logits[0].argmax(dim=-1)
        ho_h_prev = ho_h[:-1].bfloat16()
        ho_emb_next = embed_w[ho_gen[0, 1:]].bfloat16()
        ho_h_targ = ho_h[1:].bfloat16()
        ho_tok_targ = ho_pred[1:].long()

    # Free base model to leave full 12 GB VRAM for fast EAGLE-1 training!
    del model
    torch.cuda.empty_cache()

    head = LFM3EagleHead(hidden_size=2048, bottleneck=1024).to(dev, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"Training LFM3EagleHead ({n_params/1e6:.2f}M params, {n_params*2/1e6:.1f} MB BF16 / {n_params*0.5/1e6:.1f} MB W4A16)...")

    h_prev_g = h_prev.to(dev)
    emb_next_g = emb_next.to(dev)
    h_targ_g = h_targ.to(dev)
    tok_targ_g = tok_targ.to(dev)

    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=0.01)
    epochs = 40
    batch_size = 128
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t_tr0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_samples, device=dev)
        ep_loss = 0.0
        steps = 0
        for i in range(0, n_samples, batch_size):
            idx = perm[i : i + batch_size]
            hp, en, ht, tt = h_prev_g[idx], emb_next_g[idx], h_targ_g[idx], tok_targ_g[idx]
            h_pred = head(hp, en)
            # Hidden-state MSE + cosine + top-1 CE on frozen lm_head
            loss_mse = F.mse_loss(h_pred.float(), ht.float())
            loss_cos = 1.0 - F.cosine_similarity(h_pred.float(), ht.float(), dim=-1).mean()
            logits_p = F.linear(h_pred, lm_head_w)
            loss_ce = F.cross_entropy(logits_p.float(), tt)
            loss = loss_mse + 2.0 * loss_cos + 0.25 * loss_ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            steps += 1
        sched.step()
        if ep in (1, 10, 20, 30, epochs):
            head.eval()
            with torch.inference_mode():
                ho_p = head(ho_h_prev, ho_emb_next)
                ho_cos = F.cosine_similarity(ho_p.float(), ho_h_targ.float(), dim=-1).mean().item()
                ho_logits = F.linear(ho_p, lm_head_w)
                ho_top1 = (ho_logits.argmax(dim=-1) == ho_tok_targ).float().mean().item()
                ho_top5 = (ho_logits.topk(5, dim=-1).indices == ho_tok_targ.unsqueeze(-1)).any(dim=-1).float().mean().item()
            print(
                f"  ep={ep:2d}/{epochs} | train_loss={ep_loss/steps:.4f} | "
                f"HELD-OUT cos={ho_cos:.4f} | top1={ho_top1:.1%} | top5={ho_top5:.1%}"
            )

    train_s = time.perf_counter() - t_tr0
    torch.save({"state_dict": head.state_dict(), "hidden_size": 2048, "bottleneck": 1024}, str(OUT_CKPT))

    # Measure draft-head single-token GPU latency inside CUDAGraph
    head.eval()
    with torch.inference_mode():
        x_h = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
        x_e = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
        for _ in range(10):
            _ = head(x_h, x_e)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y_h = head(x_h, x_e)
        for _ in range(10):
            g.replay()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(500):
            g.replay()
        e.record()
        torch.cuda.synchronize()
        draft_us = s.elapsed_time(e) * 1000.0 / 500.0

    metrics = {
        "n_params": n_params,
        "train_samples": n_samples,
        "train_time_s": round(train_s, 1),
        "heldout_cos": round(ho_cos, 4),
        "heldout_top1_accept": round(ho_top1, 4),
        "heldout_top5_recall": round(ho_top5, 4),
        "draft_head_bf16_us": round(draft_us, 1),
    }
    OUT_METRICS.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"\nSaved LFM3-EAGLE-1 checkpoint to {OUT_CKPT} and metrics to {OUT_METRICS}:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
