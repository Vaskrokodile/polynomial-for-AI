"""Smoke test & numerical verification for E:\\polynomial-for-AI\\qwen4_moe\\gguf_loader.py.

Tests:
  1. Zero-copy mmap load of Qwen4-35B-A3B-UD-IQ2_S Shard 1 with Hybrid VRAM + Pinned-RAM experts.
  2. Memory footprint checks (VRAM < 10.0 GB, Pinned RAM, zero OOM).
  3. GPU int64[256] ptr_table validation for both VRAM and CUDA-mapped Pinned-RAM experts.
  4. Real-weight ggml_gemv_kernels.moe_batched_gemv_gguf sanity & accuracy check against
     gguf.quants.dequantize on:
       - 1 VRAM expert (IQ2_S gate_exps & IQ3_XXS down_exps)
       - 1 Pinned-RAM expert (IQ2_S gate_exps & IQ3_XXS down_exps)
       - Mixed 8-expert batch (4 VRAM + 4 Pinned-RAM) in ONE kernel launch!
  5. Qwen4Tokenizer roundtrip (including <|im_start|> / <|im_end|> special tokens).
  6. SSDEngramReader gather_ple_rows() check (real Shard 2 or graceful zero fallback).
"""

from __future__ import annotations

import os
import sys
import time
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
import gguf.quants as gq
from gguf import GGMLQuantizationType as QType

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gguf_loader import (
    DEFAULT_MODEL_DIR,
    SHARD1_NAME,
    SHARD2_NAME,
    Qwen4HybridLoader,
)
from ggml_gemv_kernels import moe_batched_gemv_gguf


def ref_expert_gemv(raw_expert_u8: np.ndarray, qtype_id: int, x_gpu: torch.Tensor, N_out: int) -> torch.Tensor:
    qtype = QType(qtype_id)
    row_bytes = raw_expert_u8.size // N_out
    w_f32 = gq.dequantize(raw_expert_u8.reshape(N_out, row_bytes), qtype).astype(np.float32)
    w_gpu = torch.from_numpy(w_f32).to(x_gpu.device)
    return w_gpu @ x_gpu.float()


def main() -> None:
    assert torch.cuda.is_available(), "CUDA is required for test_loader.py"
    device = torch.device("cuda:0")
    shard1_path = os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME)
    shard2_path = os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Shard 1: {shard1_path}")
    print(f"Shard 2 present: {os.path.exists(shard2_path)}")

    # Default 7.5 GB VRAM expert budget keeps VRAM < 10.0 GB AND Pinned RAM < 3.5 GB;
    # can override via QWEN4_VRAM_EXPERT_BUDGET_GB=7.0
    budget_gb = float(os.environ.get("QWEN4_VRAM_EXPERT_BUDGET_GB", "7.5"))
    print(f"\n=== 1. Loading Qwen4-35B-A3B (vram_expert_budget_gb={budget_gb}, load_mtp=False) ===")
    t0 = time.perf_counter()
    loader = Qwen4HybridLoader(
        shard1_path=shard1_path,
        shard2_path=shard2_path,
        vram_expert_budget_gb=budget_gb,
        load_mtp=False,
        device="cuda:0",
        verbose=True,
    )
    elapsed = time.perf_counter() - t0
    torch.cuda.synchronize()

    stats = loader.stats
    vram_alloc_gb = stats["vram_allocated_mb"] / 1024.0
    vram_res_gb = stats["vram_reserved_mb"] / 1024.0
    pinned_gb = stats["total_pinned_ram_mb"] / 1024.0

    print(f"  Load time           : {elapsed:.2f} s")
    print(f"  VRAM allocated      : {vram_alloc_gb:.3f} GB (reserved: {vram_res_gb:.3f} GB)")
    print(f"  Backbone VRAM       : {stats['backbone_vram_mb'] / 1024.0:.3f} GB")
    print(f"  Hot Experts VRAM    : {stats['routed_vram_mb'] / 1024.0:.3f} GB")
    print(f"  Cold Experts Pinned : {pinned_gb:.3f} GB")
    print(
        f"  Hot/Cold split      : {stats['n_vram_experts_per_layer']}/256 VRAM, "
        f"{stats['n_pinned_experts_per_layer']}/256 Pinned per layer"
    )
    print(f"  SSD Engram active   : {stats['ssd_engram_available']}")

    assert vram_alloc_gb < 10.0, f"VRAM allocated {vram_alloc_gb:.3f} GB exceeds 10.0 GB limit!"
    assert pinned_gb < 3.5, f"Pinned RAM {pinned_gb:.3f} GB exceeds 3.5 GB limit!"
    assert len(loader.layers) == 40, f"Expected 40 trunk layers, got {len(loader.layers)}"
    assert stats["n_vram_experts_per_layer"] > 0 and stats["n_pinned_experts_per_layer"] > 0

    # =========================================================================
    # 2. Tensor Name Summary
    # =========================================================================
    print("\n=== 2. Tensor Name & Quant Summary ===")
    global_names = sorted(loader.globals.keys())
    blk0_names = sorted(loader.layers[0].backbone.keys())
    blk3_names = sorted(loader.layers[3].backbone.keys())
    num_backbone = len(loader.globals) + sum(len(lw.backbone) for lw in loader.layers.values())
    num_experts = sum(len(lw.routed_experts) for lw in loader.layers.values())

    qtype_counts = Counter(t.ggml_type for t in loader.globals.values())
    for lw in loader.layers.values():
        for t in lw.backbone.values():
            qtype_counts[t.ggml_type] += 1
    exp_qtype_counts = Counter()
    for lw in loader.layers.values():
        for ht in lw.routed_experts.values():
            exp_qtype_counts[ht.ggml_type] += 1

    layer_kinds = Counter(lw.kind for lw in loader.layers.values())
    print(f"  Total loaded tensors : {num_backbone} backbone + {num_experts} routed expert tensors")
    print(f"  Layer kinds          : {dict(layer_kinds)}")
    print(f"  Global tensors ({len(global_names)}): {global_names}")
    print(f"  blk.0 ({loader.layers[0].kind}) backbone ({len(blk0_names)}): {blk0_names}")
    print(f"  blk.3 ({loader.layers[3].kind}) backbone ({len(blk3_names)}): {blk3_names}")
    print(f"  Backbone quant counts: {dict(qtype_counts)}")
    print(f"  Expert quant counts  : {dict(exp_qtype_counts)}")

    # =========================================================================
    # 3. Pointer Table Verification
    # =========================================================================
    print("\n=== 3. HybridExpertTensor ptr_table Verification ===")
    for lid, suffix in (
        (0, "ffn_gate_exps.weight"),
        (0, "ffn_up_exps.weight"),
        (0, "ffn_down_exps.weight"),
        (39, "ffn_gate_exps.weight"),
    ):
        ht = loader.layers[lid].routed_experts[suffix]
        assert ht.ptr_table.shape == (256,), f"{ht.name} ptr_table shape {ht.ptr_table.shape}"
        assert ht.ptr_table.dtype == torch.int64, f"{ht.name} ptr_table dtype {ht.ptr_table.dtype}"
        assert ht.ptr_table.is_cuda, f"{ht.name} ptr_table must be on CUDA"
        ptrs = ht.ptr_table.cpu().tolist()
        assert all(p > 0 for p in ptrs), f"{ht.name} contains zero/negative device pointer!"
        assert len(set(ptrs)) == 256, f"{ht.name} duplicate pointers in ptr_table!"
        print(
            f"  [OK] {ht.name:<30s} | {ht.ggml_type:<7s} | K={ht.K:<4d} N={ht.N_out:<4d} | "
            f"vram_e0=0x{ptrs[0]:x} | pin_e{ht.n_vram}=0x{ptrs[ht.n_vram]:x}"
        )

    # =========================================================================
    # 4. Real-Weight ggml_gemv_kernels.moe_batched_gemv_gguf Sanity & Accuracy
    # =========================================================================
    print("\n=== 4. moe_batched_gemv_gguf Real-Weight Sanity (VRAM + Pinned-RAM + Mixed Top-8) ===")
    torch.manual_seed(42)

    for suffix in ("ffn_gate_exps.weight", "ffn_down_exps.weight"):
        ht = loader.layers[0].routed_experts[suffix]
        x = torch.randn((ht.K,), device=device, dtype=torch.float32) * 0.25

        e_vram = 0
        e_pin = ht.n_vram
        e_pin_last = ht.n_experts - 1

        # 4A. Single VRAM expert
        eid_vram = torch.tensor([e_vram], device=device, dtype=torch.int64)
        out_vram = torch.empty((1, ht.N_out), device=device, dtype=torch.float32)
        moe_batched_gemv_gguf(
            None, x, None, out_vram, ht.ggml_type_id, ht.N_out, ht.K, 1, 0,
            ptr_table=ht.select_ptrs(eid_vram),
        )
        raw_vram = ht.vram_buf[e_vram].cpu().numpy()
        ref_vram = ref_expert_gemv(raw_vram, ht.ggml_type_id, x, ht.N_out)
        cos_v = float(F.cosine_similarity(out_vram[0].unsqueeze(0), ref_vram.unsqueeze(0)).item())
        max_v = float((out_vram[0] - ref_vram).abs().max().item())
        assert torch.isfinite(out_vram).all() and cos_v > 0.99999, f"VRAM mismatch on {ht.name}: cos={cos_v}, max={max_v}"

        # 4B. Single Pinned-RAM expert
        eid_pin = torch.tensor([e_pin], device=device, dtype=torch.int64)
        out_pin = torch.empty((1, ht.N_out), device=device, dtype=torch.float32)
        moe_batched_gemv_gguf(
            None, x, None, out_pin, ht.ggml_type_id, ht.N_out, ht.K, 1, 0,
            ptr_table=ht.select_ptrs(eid_pin),
        )
        raw_pin = ht.pinned_buf[0].numpy()
        ref_pin = ref_expert_gemv(raw_pin, ht.ggml_type_id, x, ht.N_out)
        cos_p = float(F.cosine_similarity(out_pin[0].unsqueeze(0), ref_pin.unsqueeze(0)).item())
        max_p = float((out_pin[0] - ref_pin).abs().max().item())
        assert torch.isfinite(out_pin).all() and cos_p > 0.99999, f"Pinned mismatch on {ht.name}: cos={cos_p}, max={max_p}"

        # 4C. Mixed Top-8 batch (4 VRAM + 4 Pinned-RAM in ONE kernel launch!)
        mixed_ids = [0, 1, 2, ht.n_vram - 1, e_pin, e_pin + 1, e_pin + 2, e_pin_last]
        eid_mix = torch.tensor(mixed_ids, device=device, dtype=torch.int64)
        out_mix = torch.empty((8, ht.N_out), device=device, dtype=torch.float32)
        moe_batched_gemv_gguf(
            None, x, None, out_mix, ht.ggml_type_id, ht.N_out, ht.K, 8, 0,
            ptr_table=ht.select_ptrs(eid_mix),
        )
        torch.cuda.synchronize()
        diff_slot0 = float((out_mix[0] - out_vram[0]).abs().max().item())
        diff_slot4 = float((out_mix[4] - out_pin[0]).abs().max().item())
        assert diff_slot0 < 1e-5 and diff_slot4 < 1e-5, f"Mixed batch mismatch: {diff_slot0}, {diff_slot4}"

        print(
            f"  [PASS] {ht.name:<28s} ({ht.ggml_type:<7s}) | "
            f"VRAM(e={e_vram}) cos={cos_v:.7f} max={max_v:.2e} | "
            f"Pinned(e={e_pin}) cos={cos_p:.7f} max={max_p:.2e} | "
            f"Mixed8 exact={diff_slot0:.1e}/{diff_slot4:.1e}"
        )

    # =========================================================================
    # 5. Tokenizer Roundtrip
    # =========================================================================
    print("\n=== 5. Qwen4Tokenizer Roundtrip ===")
    tok = loader.tokenizer
    print(f"  vocab_size={tok.vocab_size}, eos_token_id={tok.eos_token_id}, pad_token_id={tok.pad_token_id}")
    assert tok.eos_token_id == 248046, f"Unexpected eos_token_id: {tok.eos_token_id}"
    assert tok.pad_token_id == 248044, f"Unexpected pad_token_id: {tok.pad_token_id}"
    sample = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(sample)
    decoded = tok.decode(ids, skip_special_tokens=False)
    print(f"  Encoded ({len(ids)} tokens): {ids}")
    print(f"  Decoded: {decoded!r}")
    assert decoded == sample, f"Tokenizer roundtrip mismatch: {decoded!r} != {sample!r}"
    print("  [PASS] Tokenizer exact roundtrip verified!")

    # =========================================================================
    # 6. SSD Engram Reader
    # =========================================================================
    print("\n=== 6. SSDEngramReader Check ===")
    ple = loader.engram.gather_ple_rows([0, 1, 42, 100])
    assert ple.shape == (4, 128) and ple.dtype == torch.float32, f"Unexpected PLE output: {ple.shape}, {ple.dtype}"
    print(
        f"  available={loader.engram.available}, gather_ple_rows([0,1,42,100]) -> "
        f"shape={tuple(ple.shape)}, dtype={ple.dtype}, norm={ple.norm().item():.4f}"
    )
    print("  [PASS] SSDEngramReader verified!")

    loader.close()
    print("\nALL QWEN4 HYBRID LOADER TESTS PASSED!")


if __name__ == "__main__":
    main()
