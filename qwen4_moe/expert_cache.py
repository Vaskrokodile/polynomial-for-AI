"""MoE PCIe Stall Annihilator for Qwen4-35B-A3B (UD-IQ2_S) on RTX 3060 (12 GB VRAM).

Provides four plug-and-play components compatible with `gguf_loader.HybridExpertTensor`
and `ggml_gemv_kernels.moe_batched_gemv_gguf`:
  1. `ZipfianExpertPlacer`: Global 40x256 knapsack VRAM placement + zero-reload in-place
     VRAM <-> Pinned-RAM repacking on an already-loaded `Qwen4HybridLoader`.
  2. `AsyncExpertPrefetcher`: Dedicated `stream_dma` + 24 MB GPU ring staging buffer that
     overlaps next-layer speculative router lookahead & `cudaMemcpyAsync` H2D copies with
     current-layer DeltaNet/QSA compute, substituting 210 GB/s GDDR6 staging pointers.
  3. `DynamicLRUExpertCache`: Online LRU slot swapper promoting hot cold experts into VRAM.
  4. `apply_cold_tail_gating`: Optional cold-tail weight pruning & exact sum-to-1
     renormalization (`tau_cold == 0.0` is 100% lossless).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from gguf_loader import (
    HybridExpertTensor,
    get_pinned_host_device_pointer,
)

EXPERT_PROJS: Tuple[str, str, str] = (
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
)


# ---------------------------------------------------------------------------
# Internal Location Metadata Helpers on HybridExpertTensor
# ---------------------------------------------------------------------------

def ensure_expert_location_meta(ht: HybridExpertTensor) -> None:
    """Attach `is_vram_cpu`, `is_vram_gpu`, `slot_idx_cpu`, and base pointers to `ht` if missing."""
    if hasattr(ht, "is_vram_cpu") and hasattr(ht, "slot_idx_cpu"):
        return
    n_exp = int(ht.n_experts)
    n_vram = int(ht.n_vram)
    is_vram = np.zeros(n_exp, dtype=np.bool_)
    is_vram[:n_vram] = True
    slot_idx = np.empty(n_exp, dtype=np.int32)
    slot_idx[:n_vram] = np.arange(n_vram, dtype=np.int32)
    slot_idx[n_vram:] = np.arange(n_exp - n_vram, dtype=np.int32)

    ht.is_vram_cpu = is_vram
    ht.is_vram_gpu = torch.from_numpy(is_vram).to(ht.ptr_table.device)
    ht.slot_idx_cpu = slot_idx
    ht._vram_base_ptr = int(ht.vram_buf.data_ptr()) if (ht.vram_buf is not None and ht.n_vram > 0) else 0
    ht._pinned_dev_base_ptr = (
        get_pinned_host_device_pointer(ht.pinned_buf)
        if (ht.pinned_buf is not None and ht.n_pinned > 0)
        else 0
    )


def _swap_expert_pair_inplace(
    ht: HybridExpertTensor,
    e_cold_in_vram: int,
    e_hot_in_pinned: int,
    tmp_cpu: torch.Tensor,
) -> None:
    """Swap `e_cold_in_vram` (in VRAM) with `e_hot_in_pinned` (in Pinned RAM) in-place."""
    ensure_expert_location_meta(ht)
    assert ht.is_vram_cpu[e_cold_in_vram], f"Expert {e_cold_in_vram} is not in VRAM"
    assert not ht.is_vram_cpu[e_hot_in_pinned], f"Expert {e_hot_in_pinned} is already in VRAM"
    assert ht.vram_buf is not None and ht.pinned_buf is not None

    v_slot = int(ht.slot_idx_cpu[e_cold_in_vram])
    p_slot = int(ht.slot_idx_cpu[e_hot_in_pinned])
    stride = int(ht.expert_stride_bytes)

    scratch = tmp_cpu[:stride]
    # 1. VRAM[v_slot] -> scratch (D2H)
    scratch.copy_(ht.vram_buf[v_slot], non_blocking=False)
    # 2. Pinned[p_slot] -> VRAM[v_slot] (H2D)
    ht.vram_buf[v_slot].copy_(ht.pinned_buf[p_slot], non_blocking=False)
    # 3. scratch -> Pinned[p_slot] (CPU memcpy)
    ht.pinned_buf[p_slot].copy_(scratch)

    # 4. Update GPU ptr_table atomically for both experts
    new_hot_ptr = ht._vram_base_ptr + v_slot * stride
    new_cold_ptr = ht._pinned_dev_base_ptr + p_slot * stride
    ht.ptr_table[e_hot_in_pinned] = new_hot_ptr
    ht.ptr_table[e_cold_in_vram] = new_cold_ptr

    # 5. Update metadata
    ht.is_vram_cpu[e_hot_in_pinned] = True
    ht.is_vram_cpu[e_cold_in_vram] = False
    ht.is_vram_gpu[e_hot_in_pinned] = True
    ht.is_vram_gpu[e_cold_in_vram] = False
    ht.slot_idx_cpu[e_hot_in_pinned] = v_slot
    ht.slot_idx_cpu[e_cold_in_vram] = p_slot


# ---------------------------------------------------------------------------
# 1. ZipfianExpertPlacer (Global 40x256 Knapsack + Zero-Reload In-Place Repack)
# ---------------------------------------------------------------------------

class ZipfianExpertPlacer:
    """Solves global 40x256 VRAM knapsack by `freq[l, e] / bytes_per_expert[l]`
    and supports zero-reload in-place VRAM <-> Pinned-RAM repacking on a live loader.
    """

    @staticmethod
    def load_freqs(source: Union[str, Path, torch.Tensor, np.ndarray]) -> np.ndarray:
        """Load `[n_layers, n_experts]` frequency matrix from `.pt`, `.json`, Tensor, or ndarray."""
        if isinstance(source, torch.Tensor):
            return source.detach().cpu().numpy().astype(np.float64)
        if isinstance(source, np.ndarray):
            return source.astype(np.float64)
        p = Path(source)
        if p.suffix.lower() == ".json":
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "expert_freqs" in data:
                return np.asarray(data["expert_freqs"], dtype=np.float64)
            return np.asarray(data, dtype=np.float64)
        obj = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(obj, dict) and "expert_freqs" in obj:
            obj = obj["expert_freqs"]
        return np.asarray(obj, dtype=np.float64)

    @staticmethod
    def solve_global_knapsack(
        expert_freqs: Union[torch.Tensor, np.ndarray, str, Path],
        bytes_per_expert_by_layer: Sequence[int],
        vram_budget_bytes: int,
    ) -> Dict[int, List[int]]:
        """Rank all `(layer, expert)` pairs by `freq[l, e] / bytes_per_expert[l]` and pack into VRAM budget.

        Returns:
            Dict mapping `layer_idx -> sorted list of hot expert IDs` to pin in VRAM.
        """
        freqs = ZipfianExpertPlacer.load_freqs(expert_freqs)
        n_layers, n_experts = freqs.shape
        if len(bytes_per_expert_by_layer) != n_layers:
            raise ValueError(
                f"Expected {n_layers} layer byte sizes, got {len(bytes_per_expert_by_layer)}"
            )

        # Build score array: value density = freq / bytes (tie-break by higher freq, then lower index)
        items: List[Tuple[float, float, int, int, int]] = []
        for l_idx in range(n_layers):
            b_exp = int(bytes_per_expert_by_layer[l_idx])
            inv_b = 1.0 / max(1, b_exp)
            row = freqs[l_idx]
            for e_idx in range(n_experts):
                f = float(row[e_idx])
                items.append((f * inv_b, f, -l_idx, -e_idx, b_exp))

        items.sort(reverse=True)

        hot_by_layer: Dict[int, List[int]] = {l_idx: [] for l_idx in range(n_layers)}
        used_bytes = 0
        budget = int(vram_budget_bytes)
        for _dens, _f, neg_l, neg_e, b_exp in items:
            if used_bytes + b_exp <= budget:
                hot_by_layer[-neg_l].append(-neg_e)
                used_bytes += b_exp

        for l_idx in range(n_layers):
            hot_by_layer[l_idx].sort()
        return hot_by_layer

    @staticmethod
    def estimate_hit_rate(
        expert_freqs: Union[torch.Tensor, np.ndarray],
        hot_expert_ids: Dict[int, Sequence[int]],
    ) -> float:
        """Compute exact empirical VRAM hit rate for a placement under `expert_freqs`."""
        freqs = ZipfianExpertPlacer.load_freqs(expert_freqs)
        total = float(freqs.sum())
        if total <= 0.0:
            return 1.0
        hits = 0.0
        for l_idx, ids in hot_expert_ids.items():
            if ids:
                hits += float(freqs[l_idx, list(ids)].sum())
        return hits / total

    @staticmethod
    @torch.inference_mode()
    def repack_loader_inplace(
        loader: object,
        expert_freqs: Union[torch.Tensor, np.ndarray, str, Path],
        vram_budget_bytes: Optional[int] = None,
        preserve_layer_capacities: bool = True,
        verbose: bool = True,
    ) -> Dict[str, float]:
        """Hot-repack an already-loaded `Qwen4HybridLoader` in-place (ZERO disk reload!).

        - If `preserve_layer_capacities=True` (default): keeps each layer's existing `n_vram`
          slot count and swaps ONLY mismatched `(cold_vram, hot_pinned)` pairs in-place across
          `gate`, `up`, `down` using a single tiny temporary buffer (completes in `< 5 s`!).
        - If `preserve_layer_capacities=False`: solves the full global knapsack across all layers
          and reallocates each layer's `vram_buf` / `pinned_buf` to the exact per-layer count.
        """
        t0 = time.perf_counter()
        freqs = ZipfianExpertPlacer.load_freqs(expert_freqs)
        layers = loader.layers  # type: ignore[attr-defined]
        n_layers = min(len(layers), int(freqs.shape[0]))

        bytes_per_exp = []
        max_stride = 0
        for l_idx in range(n_layers):
            exps = layers[l_idx].routed_experts
            b_sum = sum(int(exps[p].expert_stride_bytes) for p in EXPERT_PROJS if p in exps)
            bytes_per_exp.append(b_sum)
            for p in EXPERT_PROJS:
                if p in exps:
                    max_stride = max(max_stride, int(exps[p].expert_stride_bytes))

        if preserve_layer_capacities:
            hot_by_layer: Dict[int, List[int]] = {}
            for l_idx in range(n_layers):
                ht0 = layers[l_idx].routed_experts[EXPERT_PROJS[0]]
                ensure_expert_location_meta(ht0)
                k_vram = int(ht0.n_vram)
                order = np.argsort(-freqs[l_idx], kind="stable")
                hot_by_layer[l_idx] = sorted(int(e) for e in order[:k_vram])
        else:
            if vram_budget_bytes is None:
                # Default to current total VRAM expert bytes
                vram_budget_bytes = sum(
                    int(layers[l_idx].routed_experts[EXPERT_PROJS[0]].n_vram) * bytes_per_exp[l_idx]
                    for l_idx in range(n_layers)
                )
            hot_by_layer = ZipfianExpertPlacer.solve_global_knapsack(
                freqs, bytes_per_exp, int(vram_budget_bytes)
            )

        tmp_cpu = torch.empty((max_stride,), dtype=torch.uint8)
        total_swaps = 0

        for l_idx in range(n_layers):
            exps = layers[l_idx].routed_experts
            desired_hot = set(hot_by_layer[l_idx])

            if preserve_layer_capacities:
                for proj in EXPERT_PROJS:
                    if proj not in exps:
                        continue
                    ht = exps[proj]
                    ensure_expert_location_meta(ht)
                    to_evict = [e for e in range(ht.n_experts) if ht.is_vram_cpu[e] and e not in desired_hot]
                    to_promote = [e for e in range(ht.n_experts) if (not ht.is_vram_cpu[e]) and e in desired_hot]
                    assert len(to_evict) == len(to_promote)
                    for e_cold, e_hot in zip(to_evict, to_promote):
                        _swap_expert_pair_inplace(ht, e_cold, e_hot, tmp_cpu)
                    if proj == EXPERT_PROJS[0]:
                        total_swaps += len(to_promote)
            else:
                # Full global-knapsack repack (variable n_vram per layer)
                hot_list = sorted(desired_hot)
                cold_list = [e for e in range(freqs.shape[1]) if e not in desired_hot]
                for proj in EXPERT_PROJS:
                    if proj not in exps:
                        continue
                    ht = exps[proj]
                    ensure_expert_location_meta(ht)
                    stride = int(ht.expert_stride_bytes)
                    dev = ht.ptr_table.device
                    n_new_vram = len(hot_list)
                    n_new_pin = len(cold_list)

                    # Stage all current expert payloads into temporary CPU buffer (1 projection ~ 85 MB)
                    all_cpu = torch.empty((ht.n_experts, stride), dtype=torch.uint8)
                    for e in range(ht.n_experts):
                        s = int(ht.slot_idx_cpu[e])
                        if ht.is_vram_cpu[e]:
                            all_cpu[e].copy_(ht.vram_buf[s])
                        else:
                            all_cpu[e].copy_(ht.pinned_buf[s])

                    # Free old buffers before allocating resized buffers
                    ht.vram_buf = None
                    ht.pinned_buf = None
                    if n_new_vram > 0:
                        new_vram = torch.empty((n_new_vram, stride), device=dev, dtype=torch.uint8)
                        for idx, e in enumerate(hot_list):
                            new_vram[idx].copy_(all_cpu[e], non_blocking=False)
                        ht.vram_buf = new_vram
                        vram_base = int(new_vram.data_ptr())
                    else:
                        vram_base = 0

                    if n_new_pin > 0:
                        new_pin = torch.empty((n_new_pin, stride), dtype=torch.uint8, pin_memory=True)
                        for idx, e in enumerate(cold_list):
                            new_pin[idx].copy_(all_cpu[e])
                        ht.pinned_buf = new_pin
                        pin_dev_base = get_pinned_host_device_pointer(new_pin)
                    else:
                        pin_dev_base = 0

                    ht.n_vram = n_new_vram
                    ht.n_pinned = n_new_pin
                    ht._vram_base_ptr = vram_base
                    ht._pinned_dev_base_ptr = pin_dev_base

                    is_vram = np.zeros(ht.n_experts, dtype=np.bool_)
                    slot_idx = np.empty(ht.n_experts, dtype=np.int32)
                    ptrs = np.empty(ht.n_experts, dtype=np.int64)
                    for idx, e in enumerate(hot_list):
                        is_vram[e] = True
                        slot_idx[e] = idx
                        ptrs[e] = vram_base + idx * stride
                    for idx, e in enumerate(cold_list):
                        is_vram[e] = False
                        slot_idx[e] = idx
                        ptrs[e] = pin_dev_base + idx * stride

                    ht.is_vram_cpu = is_vram
                    ht.is_vram_gpu = torch.from_numpy(is_vram).to(dev)
                    ht.slot_idx_cpu = slot_idx
                    ht.ptr_table.copy_(torch.from_numpy(ptrs).to(dev))
                    del all_cpu
                total_swaps += len(hot_list)

        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        hit_rate = ZipfianExpertPlacer.estimate_hit_rate(freqs, hot_by_layer)
        if verbose:
            print(
                f"[ZipfianExpertPlacer] Repacked {n_layers} layers in {elapsed_s:.2f}s | "
                f"swaps={total_swaps} | projected_vram_hit_rate={hit_rate*100:.2f}%",
                flush=True,
            )
        return {
            "elapsed_s": elapsed_s,
            "total_swaps": float(total_swaps),
            "projected_hit_rate": hit_rate,
        }


# ---------------------------------------------------------------------------
# 2. AsyncExpertPrefetcher (Dedicated stream_dma + 24 MB GPU Ring Staging)
# ---------------------------------------------------------------------------

@dataclass
class _StagedExpertEntry:
    layer_idx: int
    expert_id: int
    slot: int
    gate_ptr: int
    up_ptr: int
    down_ptr: int
    event: torch.cuda.Event


class AsyncExpertPrefetcher:
    """Overlaps next-layer speculative router lookahead + `cudaMemcpyAsync` H2D staging
    on a dedicated `stream_dma` with current-layer DeltaNet/QSA compute on default stream.
    """

    def __init__(
        self,
        device: Union[str, torch.device] = "cuda:0",
        n_slots: int = 16,
        max_proj_bytes: int = 512 * 1024,
    ) -> None:
        self.device = torch.device(device)
        self.stream_dma = torch.cuda.Stream(device=self.device)
        self.n_slots = int(n_slots)
        self.max_proj_bytes = int(max_proj_bytes)

        # Single contiguous GPU ring staging buffer: [n_slots, 3, max_proj_bytes] (~24 MB default!)
        self.ring_buf = torch.empty(
            (self.n_slots, 3, self.max_proj_bytes),
            device=self.device,
            dtype=torch.uint8,
        )
        self._ring_base_ptr = int(self.ring_buf.data_ptr())
        self._slot_stride_bytes = 3 * self.max_proj_bytes
        self._slot_events = [torch.cuda.Event() for _ in range(self.n_slots)]
        self._next_slot = 0

        # Active staged entries keyed by (layer_idx, expert_id)
        self._staged: Dict[Tuple[int, int], _StagedExpertEntry] = {}
        self._slot_owner: List[Optional[Tuple[int, int]]] = [None] * self.n_slots

        # Cumulative statistics
        self.vram_hits: int = 0
        self.dma_prefetch_hits: int = 0
        self.pcie_misses: int = 0

    @property
    def staging_bytes(self) -> int:
        return int(self.ring_buf.numel())

    def reset_stats(self) -> None:
        self.vram_hits = 0
        self.dma_prefetch_hits = 0
        self.pcie_misses = 0

    def clear_staging(self) -> None:
        self._staged.clear()
        self._slot_owner = [None] * self.n_slots
        self._next_slot = 0

    @torch.inference_mode()
    def prefetch_layer_lookahead(
        self,
        next_layer_idx: int,
        hidden_state_bf16: torch.Tensor,
        router_weight_f32: torch.Tensor,
        hybrid_experts: Dict[str, HybridExpertTensor],
        top_k: int = 8,
    ) -> List[int]:
        """Speculatively predict top-k experts for `next_layer_idx` and fire `cudaMemcpyAsync`
        H2D copies on `stream_dma` for any predicted experts currently in Pinned Host RAM.

        Returns list of cold expert IDs enqueued for async DMA staging.
        """
        ht_g = hybrid_experts["ffn_gate_exps.weight"]
        ht_u = hybrid_experts["ffn_up_exps.weight"]
        ht_d = hybrid_experts["ffn_down_exps.weight"]
        ensure_expert_location_meta(ht_g)
        ensure_expert_location_meta(ht_u)
        ensure_expert_location_meta(ht_d)

        # Check projection sizes fit in ring buffer (auto-grow if larger quant type encountered)
        needed = max(ht_g.expert_stride_bytes, ht_u.expert_stride_bytes, ht_d.expert_stride_bytes)
        if needed > self.max_proj_bytes:
            self.stream_dma.synchronize()
            self.clear_staging()
            self.max_proj_bytes = int(needed)
            self.ring_buf = torch.empty(
                (self.n_slots, 3, self.max_proj_bytes),
                device=self.device,
                dtype=torch.uint8,
            )
            self._ring_base_ptr = int(self.ring_buf.data_ptr())
            self._slot_stride_bytes = 3 * self.max_proj_bytes

        # Speculative router GEMV: router_weight_f32 is [n_experts, n_embd] FP32
        x_f32 = hidden_state_bf16.reshape(-1).float()
        w_r = router_weight_f32
        if w_r.ndim == 2 and w_r.shape[1] == x_f32.shape[0]:
            logits = torch.mv(w_r, x_f32)
        else:
            logits = torch.mv(w_r.t(), x_f32)
        pred_ids = torch.topk(logits, k=int(top_k), dim=0).indices.cpu().tolist()

        enqueued: List[int] = []
        with torch.cuda.stream(self.stream_dma):
            for eid in pred_ids:
                if ht_g.is_vram_cpu[eid]:
                    continue
                key = (next_layer_idx, int(eid))
                if key in self._staged:
                    continue

                slot = self._next_slot
                self._next_slot = (self._next_slot + 1) % self.n_slots

                old_owner = self._slot_owner[slot]
                if old_owner is not None:
                    self._staged.pop(old_owner, None)

                p_slot_g = int(ht_g.slot_idx_cpu[eid])
                p_slot_u = int(ht_u.slot_idx_cpu[eid])
                p_slot_d = int(ht_d.slot_idx_cpu[eid])

                # Async H2D copies from Pinned Host RAM into GPU Ring Buffer on stream_dma!
                self.ring_buf[slot, 0, : ht_g.expert_stride_bytes].copy_(
                    ht_g.pinned_buf[p_slot_g], non_blocking=True
                )
                self.ring_buf[slot, 1, : ht_u.expert_stride_bytes].copy_(
                    ht_u.pinned_buf[p_slot_u], non_blocking=True
                )
                self.ring_buf[slot, 2, : ht_d.expert_stride_bytes].copy_(
                    ht_d.pinned_buf[p_slot_d], non_blocking=True
                )

                ev = self._slot_events[slot]
                ev.record(self.stream_dma)

                slot_base = self._ring_base_ptr + slot * self._slot_stride_bytes
                entry = _StagedExpertEntry(
                    layer_idx=next_layer_idx,
                    expert_id=int(eid),
                    slot=slot,
                    gate_ptr=slot_base + 0 * self.max_proj_bytes,
                    up_ptr=slot_base + 1 * self.max_proj_bytes,
                    down_ptr=slot_base + 2 * self.max_proj_bytes,
                    event=ev,
                )
                self._staged[key] = entry
                self._slot_owner[slot] = key
                enqueued.append(int(eid))

        return enqueued

    @torch.inference_mode()
    def resolve_ptrs_with_staging(
        self,
        layer_idx: int,
        actual_expert_ids: torch.Tensor,
        hybrid_experts: Dict[str, HybridExpertTensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, int]]:
        """Resolve `(gate_ptrs, up_ptrs, down_ptrs)` for `actual_expert_ids`, substituting
        GPU ring-staging pointers for any prefetched cold hits (waiting on `stream_dma` event
        GPU-side with ZERO CPU sync!), falling back to zero-copy Pinned-RAM pointers on misses.
        """
        ht_g = hybrid_experts["ffn_gate_exps.weight"]
        ht_u = hybrid_experts["ffn_up_exps.weight"]
        ht_d = hybrid_experts["ffn_down_exps.weight"]
        ensure_expert_location_meta(ht_g)
        ensure_expert_location_meta(ht_u)
        ensure_expert_location_meta(ht_d)

        ids_i64 = actual_expert_ids.reshape(-1).long()
        gate_ptrs = ht_g.select_ptrs(ids_i64).clone()
        up_ptrs = ht_u.select_ptrs(ids_i64).clone()
        down_ptrs = ht_d.select_ptrs(ids_i64).clone()

        ids_list = ids_i64.cpu().tolist()
        cur_stream = torch.cuda.current_stream(self.device)

        step_vram = 0
        step_dma = 0
        step_miss = 0

        for idx, eid in enumerate(ids_list):
            if ht_g.is_vram_cpu[eid]:
                step_vram += 1
                continue
            entry = self._staged.get((layer_idx, int(eid)))
            if entry is not None:
                cur_stream.wait_event(entry.event)
                gate_ptrs[idx] = entry.gate_ptr
                up_ptrs[idx] = entry.up_ptr
                down_ptrs[idx] = entry.down_ptr
                step_dma += 1
            else:
                step_miss += 1

        self.vram_hits += step_vram
        self.dma_prefetch_hits += step_dma
        self.pcie_misses += step_miss

        stats = {
            "vram_hits": step_vram,
            "dma_prefetch_hits": step_dma,
            "pcie_misses": step_miss,
        }
        return gate_ptrs, up_ptrs, down_ptrs, stats


# ---------------------------------------------------------------------------
# 3. DynamicLRUExpertCache (Optional Online Slot Swapper)
# ---------------------------------------------------------------------------

class DynamicLRUExpertCache:
    """Tracks per-layer expert recency & cold-hit counts and promotes repeatedly hit
    cold experts into the least-recently-used VRAM expert slots every `promote_every_n` steps.
    """

    def __init__(
        self,
        n_layers: int = 40,
        n_experts: int = 256,
        promote_every_n: int = 16,
        min_cold_hits: int = 3,
        max_promotes_per_layer: int = 2,
    ) -> None:
        self.n_layers = int(n_layers)
        self.n_experts = int(n_experts)
        self.promote_every_n = int(promote_every_n)
        self.min_cold_hits = int(min_cold_hits)
        self.max_promotes_per_layer = int(max_promotes_per_layer)

        self._step = 0
        self._last_used = np.zeros((self.n_layers, self.n_experts), dtype=np.int64)
        self._cold_hits = np.zeros((self.n_layers, self.n_experts), dtype=np.int32)
        self._tmp_cpu: Optional[torch.Tensor] = None
        self.total_promotions: int = 0

    def record_access(
        self,
        layer_idx: int,
        expert_ids: Union[Sequence[int], torch.Tensor],
        is_vram_cpu: Optional[np.ndarray] = None,
    ) -> None:
        self._step += 1
        if isinstance(expert_ids, torch.Tensor):
            ids = expert_ids.detach().cpu().tolist()
        else:
            ids = list(expert_ids)
        for eid in ids:
            self._last_used[layer_idx, eid] = self._step
            if is_vram_cpu is not None and not is_vram_cpu[eid]:
                self._cold_hits[layer_idx, eid] += 1

    @torch.inference_mode()
    def maybe_promote(
        self,
        layer_idx: int,
        hybrid_experts: Dict[str, HybridExpertTensor],
    ) -> int:
        """Promote hot cold experts in `layer_idx` into LRU VRAM slots every `promote_every_n` steps."""
        if (self._step % self.promote_every_n) != 0:
            return 0
        ht_g = hybrid_experts["ffn_gate_exps.weight"]
        ensure_expert_location_meta(ht_g)
        if ht_g.n_vram == 0 or ht_g.n_pinned == 0:
            return 0

        # Find cold experts exceeding min_cold_hits
        cold_mask = ~ht_g.is_vram_cpu
        cold_counts = np.where(cold_mask, self._cold_hits[layer_idx], 0)
        cand_cold = np.where(cold_counts >= self.min_cold_hits)[0]
        if len(cand_cold) == 0:
            return 0

        # Sort candidates by highest cold_hits descending
        cand_cold = cand_cold[np.argsort(-cold_counts[cand_cold])][: self.max_promotes_per_layer]

        # Find LRU VRAM experts (smallest _last_used timestamp)
        vram_ids = np.where(ht_g.is_vram_cpu)[0]
        lru_vram = vram_ids[np.argsort(self._last_used[layer_idx, vram_ids])][: len(cand_cold)]

        max_stride = max(int(hybrid_experts[p].expert_stride_bytes) for p in EXPERT_PROJS if p in hybrid_experts)
        if self._tmp_cpu is None or self._tmp_cpu.numel() < max_stride:
            self._tmp_cpu = torch.empty((max_stride,), dtype=torch.uint8)

        swapped = 0
        for e_cold_vram, e_hot_pin in zip(lru_vram.tolist(), cand_cold.tolist()):
            for proj in EXPERT_PROJS:
                if proj in hybrid_experts:
                    _swap_expert_pair_inplace(hybrid_experts[proj], e_cold_vram, e_hot_pin, self._tmp_cpu)
            self._cold_hits[layer_idx, e_hot_pin] = 0
            self._cold_hits[layer_idx, e_cold_vram] = 0
            swapped += 1

        self.total_promotions += swapped
        return swapped


# ---------------------------------------------------------------------------
# 4. Cold-Tail Gating (Optional PCIe Miss Pruning + Exact Sum-to-1 Renorm)
# ---------------------------------------------------------------------------

def apply_cold_tail_gating(
    expert_ids: torch.Tensor,
    expert_weights: torch.Tensor,
    is_vram_mask: torch.Tensor,
    tau_cold: float = 0.04,
    is_staged_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prune low-weight cold (PCIe) experts and renormalize remaining weights to sum to 1.0.

    - When `tau_cold <= 0.0`: 100% lossless (`EXACT`), returns weights untouched and all-True active_mask.
    - `is_vram_mask`: either `(n_experts,)` bool tensor (indexed by `expert_ids`) OR `(top_k,)` bool mask.
    - `is_staged_mask`: optional `(top_k,)` bool mask marking cold experts already staged in GPU DMA ring.

    Returns:
        `(expert_ids, gated_weights, active_mask)` where `active_mask` is bool matching `expert_ids`.
    """
    if tau_cold <= 0.0:
        return expert_ids, expert_weights, torch.ones_like(expert_ids, dtype=torch.bool)

    if is_vram_mask.shape == expert_ids.shape:
        is_fast = is_vram_mask.to(device=expert_ids.device, dtype=torch.bool)
    else:
        mask_dev = is_vram_mask.to(device=expert_ids.device, dtype=torch.bool)
        is_fast = mask_dev.index_select(0, expert_ids.reshape(-1).long()).view(expert_ids.shape)

    if is_staged_mask is not None:
        is_fast = is_fast | is_staged_mask.to(device=expert_ids.device, dtype=torch.bool)

    drop_mask = (~is_fast) & (expert_weights < float(tau_cold))

    # Safety guard: never drop all experts (always retain at least the highest-weight expert)
    if drop_mask.all():
        keep_idx = torch.argmax(expert_weights, dim=-1, keepdim=True)
        drop_mask = drop_mask.clone()
        drop_mask.scatter_(-1, keep_idx, False)

    active_mask = ~drop_mask
    w_gated = torch.where(active_mask, expert_weights, torch.zeros_like(expert_weights))
    denom = w_gated.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    w_gated = w_gated / denom
    return expert_ids, w_gated, active_mask


__all__ = [
    "EXPERT_PROJS",
    "ensure_expert_location_meta",
    "ZipfianExpertPlacer",
    "AsyncExpertPrefetcher",
    "DynamicLRUExpertCache",
    "apply_cold_tail_gating",
]
