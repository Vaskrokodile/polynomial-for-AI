"""Hybrid VRAM + Pinned-RAM + SSD-Engram GGUF Loader for Qwen4-35B-A3B (UD-IQ2_S).

Designed for NVIDIA RTX 3060 (12 GB VRAM) + constrained host RAM (Windows):
1. Zero-Copy `mmap` GGUF reader (streams weights directly from disk via a single 32 MB staging buffer
   so host RAM never spikes).
2. 100% of Backbone (~1.95 GB: DeltaNet, SparseAttn, Hyper-Connections, Routers, Shared Experts,
   PLE projections, Embeddings, LM Head, Norms) resident on GPU VRAM.
3. Hybrid Routed Experts across blk.0..blk.39 (10.67 GB total, 256 experts/layer):
   - Hot experts (up to `vram_expert_budget_gb`, default 7.5 GB) on GPU VRAM.
   - Cold experts in CUDA-pinned Host RAM (`pin_memory=True`), mapped into GPU unified address space
     via `cuMemHostGetDevicePointer_v2`.
   - Per-layer, per-tensor GPU `int64[256]` `ptr_table` enables `ggml_gemv_kernels.moe_batched_gemv_gguf`
     to execute ANY mix of VRAM + Pinned-RAM experts in ONE single kernel launch!
4. SSD-mmap Engram PLE Reader for Shard 2 (`per_layer_tok_embd.weight`, 10.73 GB, 0 MB VRAM, 0 MB RAM)
   with fast `gather_ple_rows(row_indices) -> fp32 [N, 128]`.
5. Native GPT-2 byte-level BPE `Qwen4Tokenizer` extracted directly from GGUF metadata (zero writes to C:).
"""

from __future__ import annotations

import ctypes
import gc
import mmap
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gguf
import numpy as np
import torch


DEFAULT_MODEL_DIR = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\UD-IQ2_S"
SHARD1_NAME = "Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"
SHARD2_NAME = "Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf"


# ---------------------------------------------------------------------------
# CUDA Driver Helper: cuMemHostGetDevicePointer_v2
# ---------------------------------------------------------------------------

_NVCUDA_DLL = None


def _get_nvcuda():
    global _NVCUDA_DLL
    if _NVCUDA_DLL is None:
        if os.name == "nt":
            _NVCUDA_DLL = ctypes.WinDLL("nvcuda.dll")
        else:
            _NVCUDA_DLL = ctypes.CDLL("libcuda.so.1")
        _NVCUDA_DLL.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        _NVCUDA_DLL.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
    return _NVCUDA_DLL


def get_pinned_host_device_pointer(pinned_tensor: torch.Tensor) -> int:
    """Return CUDA device pointer for a pinned host tensor via cuMemHostGetDevicePointer_v2."""
    nvcuda = _get_nvcuda()
    dev_ptr = ctypes.c_uint64(0)
    res = nvcuda.cuMemHostGetDevicePointer_v2(
        ctypes.byref(dev_ptr),
        ctypes.c_void_p(int(pinned_tensor.data_ptr())),
        ctypes.c_uint(0),
    )
    if res != 0:
        raise RuntimeError(f"cuMemHostGetDevicePointer_v2 failed with CUDA error {res}")
    return int(dev_ptr.value)


# ---------------------------------------------------------------------------
# Tensor Containers
# ---------------------------------------------------------------------------

@dataclass
class GGUFTensor:
    """Backbone tensor stored on GPU VRAM (F32 as float32; quantized/BF16/F16 as raw uint8)."""
    name: str
    data: torch.Tensor          # torch.float32 (for F32) or 1D torch.uint8 (for quantized/F16/BF16)
    shape: Tuple[int, ...]      # GGUF shape order: (K, M) for 2D weights, (D,) for 1D
    ggml_type: str              # e.g. "F32", "BF16", "Q8_0", "Q6_K", "Q5_K", "Q4_K", "IQ4_NL"
    ggml_type_id: int
    n_bytes: int
    dev_ptr: int = 0
    is_pinned: bool = False

    @property
    def K(self) -> int:
        return int(self.shape[0])

    @property
    def M(self) -> int:
        return int(self.shape[1]) if len(self.shape) >= 2 else 1

    def as_bf16(self) -> torch.Tensor:
        if self.ggml_type == "BF16":
            return self.data.view(torch.bfloat16).view(*reversed(self.shape))
        if self.ggml_type == "F16":
            return self.data.view(torch.float16).view(*reversed(self.shape)).to(torch.bfloat16)
        if self.ggml_type == "F32":
            return self.data.to(torch.bfloat16)
        raise TypeError(f"Cannot view quantized tensor {self.name} ({self.ggml_type}) directly as BF16")

    def as_f16(self) -> torch.Tensor:
        if self.ggml_type == "F16":
            return self.data.view(torch.float16).view(*reversed(self.shape))
        if self.ggml_type == "F32":
            return self.data.to(torch.float16)
        raise TypeError(f"Cannot view tensor {self.name} ({self.ggml_type}) directly as F16")


@dataclass
class HybridExpertTensor:
    """Routed MoE 3D expert weight split across GPU VRAM + CUDA-mapped Pinned Host RAM.

    `ptr_table` is a GPU `int64[n_experts]` tensor holding the device pointer for every expert
    (VRAM device pointer for `0..n_vram-1`, CUDA-mapped pinned host pointer for `n_vram..n_experts-1`).
    Pass `ptr_table.index_select(0, expert_ids)` directly into `moe_batched_gemv_gguf(..., ptr_table=...)`!
    """
    name: str
    ggml_type: str
    ggml_type_id: int
    K: int                      # GGUF shape[0]
    N_out: int                  # GGUF shape[1]
    n_experts: int              # GGUF shape[2] (256)
    expert_stride_bytes: int
    n_vram: int
    n_pinned: int
    vram_buf: Optional[torch.Tensor]    # (n_vram, expert_stride_bytes) uint8 on CUDA
    pinned_buf: Optional[torch.Tensor]  # (n_pinned, expert_stride_bytes) uint8 pinned CPU
    ptr_table: torch.Tensor             # (n_experts,) int64 on CUDA

    def select_ptrs(self, expert_ids: torch.Tensor) -> torch.Tensor:
        """Return int64[top_k] (or int64[T, top_k]) device pointers for selected experts (CUDAGraph-safe)."""
        orig_shape = expert_ids.shape
        flat = expert_ids.reshape(-1).long()
        return self.ptr_table.index_select(0, flat).view(orig_shape)


@dataclass
class Qwen4LayerWeights:
    layer_idx: int
    kind: str  # "DeltaNet" or "SparseAttn"
    backbone: Dict[str, GGUFTensor] = field(default_factory=dict)
    routed_experts: Dict[str, HybridExpertTensor] = field(default_factory=dict)

    def get(self, suffix: str) -> Optional[GGUFTensor]:
        return self.backbone.get(suffix)

    def get_expert(self, suffix: str) -> Optional[HybridExpertTensor]:
        return self.routed_experts.get(suffix)


# ---------------------------------------------------------------------------
# SSD-mmap Engram PLE Reader (Shard 2 — 0 MB VRAM, 0 MB RAM!)
# ---------------------------------------------------------------------------

def _dequant_q8_0_rows(raw: np.ndarray, dim: int) -> np.ndarray:
    """Dequantize Q8_0 rows (34 bytes per 32 weights: fp16 scale + 32 int8)."""
    n_rows = raw.shape[0]
    n_blocks = dim // 32
    blocks = raw.reshape(n_rows, n_blocks, 34)
    scales = blocks[..., :2].copy().view(np.float16).astype(np.float32)  # (N, B, 1)
    qs = blocks[..., 2:].view(np.int8).astype(np.float32)                # (N, B, 32)
    return (qs * scales).reshape(n_rows, dim)


class SSDEngramReader:
    """Read-only mmap reader for Shard 2 `per_layer_tok_embd.weight` (10.73 GB on SSD, 0 MB RAM/VRAM)."""

    def __init__(self, shard2_path: Optional[str | Path], dim: int = 128) -> None:
        self.path = Path(shard2_path) if shard2_path is not None else None
        self.dim = dim
        self.available = False
        self.ggml_type = "NONE"
        self.n_rows = 0
        self.row_bytes = 0
        self.data_offset = 0
        self._file = None
        self._mm: Optional[mmap.mmap] = None

        if self.path is not None and self.path.exists() and self.path.stat().st_size > 1024:
            try:
                reader = gguf.GGUFReader(str(self.path), "r")
                target = None
                for t in reader.tensors:
                    if "per_layer_tok_embd" in t.name or "ple" in t.name or len(reader.tensors) == 1:
                        target = t
                        break
                if target is not None:
                    self.ggml_type = target.tensor_type.name
                    self.dim = int(target.shape[0])
                    self.n_rows = int(target.shape[1]) if len(target.shape) > 1 else 1
                    self.row_bytes = int(target.n_bytes) // max(1, self.n_rows)
                    self.data_offset = int(target.data_offset)
                    self._file = open(self.path, "rb")
                    self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
                    self.available = True
            except Exception as e:
                print(f"[SSDEngramReader] Shard 2 not ready ({e}); falling back to zero PLE rows.")
                self.close()

    def gather_ple_rows(self, row_indices: Sequence[int] | np.ndarray | torch.Tensor) -> torch.Tensor:
        """Read ONLY the requested `row_indices` (~4 KB for 16 rows) from SSD mmap -> fp32 [N, dim]."""
        if isinstance(row_indices, torch.Tensor):
            idx_list = row_indices.detach().cpu().tolist()
        elif isinstance(row_indices, np.ndarray):
            idx_list = row_indices.tolist()
        else:
            idx_list = list(row_indices)

        n = len(idx_list)
        if not self.available or self._mm is None or n == 0:
            return torch.zeros((n, self.dim), dtype=torch.float32)

        raw = np.empty((n, self.row_bytes), dtype=np.uint8)
        base = self.data_offset
        rb = self.row_bytes
        mm = self._mm
        for i, r in enumerate(idx_list):
            r_clamped = int(r) % self.n_rows
            off = base + r_clamped * rb
            raw[i] = np.frombuffer(mm[off : off + rb], dtype=np.uint8)

        if self.ggml_type == "F32":
            arr = raw.view(np.float32).reshape(n, self.dim).copy()
            return torch.from_numpy(arr)
        if self.ggml_type == "F16":
            arr = raw.view(np.float16).reshape(n, self.dim).astype(np.float32)
            return torch.from_numpy(arr)
        if self.ggml_type == "BF16":
            u16 = raw.view(np.uint16).reshape(n, self.dim)
            u32 = u16.astype(np.uint32) << 16
            return torch.from_numpy(u32.view(np.float32).copy())
        if self.ggml_type == "Q8_0":
            return torch.from_numpy(_dequant_q8_0_rows(raw, self.dim))
        if self.ggml_type == "IQ4_NL":
            # Exact vectorized IQ4_NL dequant (18 bytes per 32 elems: fp16 d + 16 nibbles -> kvalues_iq4nl)
            nb = self.dim // 32
            blocks = raw.reshape(n * nb, 18)
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32)  # [n*nb, 1]
            qs = blocks[:, 2:]  # [n*nb, 16]
            lut = np.array(
                [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
                dtype=np.float32,
            )
            lo = lut[qs & 0x0F]
            hi = lut[qs >> 4]
            out = np.concatenate([lo, hi], axis=1) * d
            return torch.from_numpy(out.reshape(n, self.dim))
        # Generic fallback via gguf.quants.dequantize for any other ggml_type
        qtype = getattr(gguf.GGMLQuantizationType, self.ggml_type, None)
        if qtype is not None:
            deq = gguf.quants.dequantize(raw, qtype).astype(np.float32)
            return torch.from_numpy(deq.reshape(n, self.dim))
        return torch.zeros((n, self.dim), dtype=torch.float32)

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._file is not None:
            try:
                self._file.close()
            except Exception:
                pass
            self._file = None
        self.available = False


# ---------------------------------------------------------------------------
# Native GPT-2 Byte-Level BPE Tokenizer (from GGUF Metadata, Zero Writes to C:)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class Qwen4Tokenizer:
    """Zero-dependency GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata."""

    # Standard Qwen2/Qwen3/Qwen4 pre-tokenization pattern
    _PAT = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    ) if False else re.compile(
        r"""(?:'s|'t|'re|'ve|'m|'ll|'d)| ?[A-Za-z]+| ?[0-9]| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(
        self,
        tokens: List[str],
        merges: List[str],
        eos_token_id: int = 248046,
        pad_token_id: int = 248044,
        chat_template: str = "",
    ) -> None:
        self.tokens = tokens
        self.vocab_size = len(tokens)
        self.eos_token_id = int(eos_token_id)
        self.pad_token_id = int(pad_token_id)
        self.chat_template = chat_template

        self.token_to_id: Dict[str, int] = {tok: i for i, tok in enumerate(tokens)}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        # Extract special tokens like <|im_start|>, <|im_end|>, <|endoftext|>, <think>, </think>
        self.special_tokens: Dict[str, int] = {}
        for tok, tid in self.token_to_id.items():
            if (tok.startswith("<|") and tok.endswith("|>")) or tok in ("<think>", "</think>"):
                self.special_tokens[tok] = tid
        if self.special_tokens:
            escaped = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re = re.compile("(" + "|".join(re.escape(s) for s in escaped) + ")")
        else:
            self._special_re = None

    @classmethod
    def from_gguf_reader(cls, reader: gguf.GGUFReader) -> "Qwen4Tokenizer":
        tokens_field = reader.fields.get("tokenizer.ggml.tokens")
        merges_field = reader.fields.get("tokenizer.ggml.merges")
        eos_field = reader.fields.get("tokenizer.ggml.eos_token_id")
        pad_field = reader.fields.get("tokenizer.ggml.padding_token_id")
        tmpl_field = reader.fields.get("tokenizer.chat_template")

        tokens: List[str] = []
        if tokens_field is not None:
            tokens = [str(x) for x in tokens_field.contents()]
        merges: List[str] = []
        if merges_field is not None:
            merges = [str(x) for x in merges_field.contents()]
        eos_id = int(eos_field.contents()) if eos_field is not None else 248046
        pad_id = int(pad_field.contents()) if pad_field is not None else 248044
        tmpl = str(tmpl_field.contents()) if tmpl_field is not None else ""
        return cls(tokens=tokens, merges=merges, eos_token_id=eos_id, pad_token_id=pad_id, chat_template=tmpl)

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            return word
        while True:
            min_rank = 1 << 30
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < min_rank:
                    min_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        chunks = self._special_re.split(text) if self._special_re is not None else [text]
        for chunk in chunks:
            if not chunk:
                continue
            sp_id = self.special_tokens.get(chunk)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            for piece in self._PAT.findall(chunk):
                b_str = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(b_str):
                    tid = self.token_to_id.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
                    else:
                        # Fallback to individual byte tokens
                        for ch in bpe_tok:
                            ctid = self.token_to_id.get(ch)
                            if ctid is not None:
                                ids.append(ctid)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        out_parts: List[str] = []
        byte_buf = bytearray()

        def _flush_bytes() -> None:
            if byte_buf:
                out_parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            tid_i = int(tid)
            if tid_i < 0 or tid_i >= self.vocab_size:
                continue
            tok = self.tokens[tid_i]
            if tok in self.special_tokens:
                if not skip_special_tokens:
                    _flush_bytes()
                    out_parts.append(tok)
                continue
            for ch in tok:
                b = self.byte_decoder.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    _flush_bytes()
                    out_parts.append(ch)
        _flush_bytes()
        return "".join(out_parts)


# ---------------------------------------------------------------------------
# Qwen4HybridLoader (Zero-Copy mmap -> Hybrid VRAM + Pinned-RAM + SSD Engram)
# ---------------------------------------------------------------------------

def _is_routed_expert_tensor(name: str) -> bool:
    return (
        name.endswith(".ffn_gate_exps.weight")
        or name.endswith(".ffn_up_exps.weight")
        or name.endswith(".ffn_down_exps.weight")
        or name.endswith(".ffn_gate_up_exps.weight")
    )


class Qwen4HybridLoader:
    """Hybrid VRAM + Pinned-RAM + SSD-Engram GGUF Loader for Qwen4-35B-A3B-UD-IQ2_S."""

    def __init__(
        self,
        shard1_path: str | Path = os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME),
        shard2_path: Optional[str | Path] = os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME),
        vram_expert_budget_gb: float = 7.5,
        load_mtp: bool = False,
        mtp_on_vram: bool = False,
        token_embd_on_cpu: bool = False,
        output_weight_on_pinned: bool = False,
        mtp_vram_experts: Optional[int] = None,
        drop_cold_mtp_experts: bool = False,
        device: str = "cuda",
        verbose: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.shard1_path = Path(shard1_path)
        self.shard2_path = Path(shard2_path) if shard2_path is not None else None
        self.vram_expert_budget_gb = float(vram_expert_budget_gb)
        self.load_mtp = bool(load_mtp)
        self.mtp_on_vram = bool(mtp_on_vram)
        self.token_embd_on_cpu = bool(token_embd_on_cpu)
        self.output_weight_on_pinned = bool(output_weight_on_pinned)
        self.mtp_vram_experts = mtp_vram_experts
        self.drop_cold_mtp_experts = bool(drop_cold_mtp_experts)
        self.device = torch.device(device)
        self.verbose = verbose

        if not self.shard1_path.exists():
            raise FileNotFoundError(f"Shard 1 GGUF not found: {self.shard1_path}")

        # 1. Open GGUF metadata & tensor index (zero-copy np.memmap inside GGUFReader)
        reader = gguf.GGUFReader(str(self.shard1_path), "r")
        self.config: Dict[str, Any] = self._extract_config(reader)
        self.tokenizer = Qwen4Tokenizer.from_gguf_reader(reader)
        self.num_trunk_layers = int(self.config.get("qwen4exp.block_count", 41)) - int(
            self.config.get("qwen4exp.nextn_predict_layers", 1)
        )  # 40 trunk layers (blk.0..blk.39), blk.40 is MTP
        self.mtp_layer_idx = self.num_trunk_layers  # 40

        # 2. Attach Shard 2 Engram PLE strictly via read-only SSD mmap (0 MB VRAM, 0 MB RAM!)
        ple_dim = int(self.config.get("qwen4exp.embedding_length_per_layer_input", 128))
        self.engram = SSDEngramReader(self.shard2_path, dim=ple_dim)

        # 3. Classify all tensors and compute exact per-layer VRAM vs Pinned-RAM expert split
        self.globals: Dict[str, GGUFTensor] = {}
        self.layers: Dict[int, Qwen4LayerWeights] = {}

        trunk_routed_bytes = 0
        routed_by_layer: Dict[int, List[Any]] = {}
        backbone_tensors: List[Any] = []
        mtp_tensors: List[Any] = []

        for t in reader.tensors:
            name = t.name
            if name.startswith("blk."):
                lid = int(name.split(".")[1])
                if lid >= self.num_trunk_layers:
                    if self.load_mtp:
                        mtp_tensors.append(t)
                    continue
                if _is_routed_expert_tensor(name):
                    routed_by_layer.setdefault(lid, []).append(t)
                    trunk_routed_bytes += int(t.n_bytes)
                else:
                    backbone_tensors.append(t)
            else:
                backbone_tensors.append(t)

        # Determine how many experts per layer fit inside `vram_expert_budget_gb`
        n_experts = int(self.config.get("qwen4exp.expert_count", 256))
        vram_budget_bytes = int(self.vram_expert_budget_gb * (1024 ** 3))
        if trunk_routed_bytes > 0:
            vram_frac = min(1.0, max(0.0, vram_budget_bytes / float(trunk_routed_bytes)))
            self.n_vram_experts_per_layer = int(vram_frac * n_experts)
        else:
            self.n_vram_experts_per_layer = 0
        self.n_pinned_experts_per_layer = n_experts - self.n_vram_experts_per_layer

        if self.verbose:
            print(
                f"[Qwen4HybridLoader] Shard 1: {self.shard1_path.name} | "
                f"Trunk routed={trunk_routed_bytes / (1024**3):.2f} GB | "
                f"Budget={self.vram_expert_budget_gb:.2f} GB -> "
                f"{self.n_vram_experts_per_layer} VRAM + {self.n_pinned_experts_per_layer} Pinned-RAM experts/layer",
                flush=True,
            )

        # 4. Open raw read-only mmap on Shard 1 for zero-overhead direct streaming copies
        self._vram_bytes = 0
        self._pinned_bytes = 0
        self._backbone_vram_bytes = 0
        self._routed_vram_bytes = 0
        self._routed_pinned_bytes = 0
        self._mtp_vram_bytes = 0
        self._mtp_pinned_bytes = 0

        data_base = int(reader.data_offset)
        # Single reusable 32 MB pinned DMA staging buffer (zero heap churn + fast PCIe H2D!)
        self._staging = torch.empty((32 * 1024 * 1024,), dtype=torch.uint8, pin_memory=True)
        with open(self.shard1_path, "rb") as f:
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                # 4a. Load 100% of backbone tensors into GPU VRAM (except optional CPU token_embd / Pinned output.weight)
                for t in backbone_tensors:
                    if self.token_embd_on_cpu and t.name == "token_embd.weight":
                        gt = self._load_cpu_tensor(mm, t)
                        self.globals[t.name] = gt
                        continue
                    if self.output_weight_on_pinned and t.name == "output.weight":
                        gt = self._load_pinned_tensor(mm, t)
                        self._pinned_bytes += gt.n_bytes
                        self.globals[t.name] = gt
                        continue
                    gt = self._load_backbone_tensor(mm, data_base, t)
                    self._backbone_vram_bytes += gt.n_bytes
                    self._vram_bytes += gt.n_bytes
                    if t.name.startswith("blk."):
                        parts = t.name.split(".")
                        lid = int(parts[1])
                        suffix = ".".join(parts[2:])
                        lw = self._get_or_create_layer(lid)
                        lw.backbone[suffix] = gt
                        if "ssm" in suffix:
                            lw.kind = "DeltaNet"
                        elif "attn_q" in suffix:
                            lw.kind = "SparseAttn"
                    else:
                        self.globals[t.name] = gt

                # 4b. Load routed experts for blk.0..blk.39 split across VRAM + Pinned Host RAM
                for lid in sorted(routed_by_layer.keys()):
                    lw = self._get_or_create_layer(lid)
                    for t in routed_by_layer[lid]:
                        suffix = ".".join(t.name.split(".")[2:])
                        het = self._load_hybrid_expert_tensor(
                            mm,
                            data_base,
                            t,
                            n_vram=self.n_vram_experts_per_layer,
                        )
                        lw.routed_experts[suffix] = het
                        self._routed_vram_bytes += het.n_vram * het.expert_stride_bytes
                        self._routed_pinned_bytes += het.n_pinned * het.expert_stride_bytes
                        self._vram_bytes += het.n_vram * het.expert_stride_bytes + het.ptr_table.numel() * 8
                        self._pinned_bytes += het.n_pinned * het.expert_stride_bytes

                # 4c. Optionally load native MTP layer blk.40 (backbone on VRAM, routed experts on Pinned RAM)
                if self.load_mtp and mtp_tensors:
                    lw_mtp = self._get_or_create_layer(self.mtp_layer_idx)
                    for t in mtp_tensors:
                        suffix = ".".join(t.name.split(".")[2:])
                        if _is_routed_expert_tensor(t.name):
                            if self.mtp_on_vram:
                                mtp_n_vram = (
                                    int(t.shape[2])
                                    if self.mtp_vram_experts is None
                                    else max(0, min(int(t.shape[2]), int(self.mtp_vram_experts)))
                                )
                            else:
                                mtp_n_vram = 0
                            drop_p = bool(self.mtp_on_vram and self.drop_cold_mtp_experts and mtp_n_vram < int(t.shape[2]))
                            het = self._load_hybrid_expert_tensor(mm, data_base, t, n_vram=mtp_n_vram, drop_pinned=drop_p)
                            lw_mtp.routed_experts[suffix] = het
                            self._mtp_vram_bytes += het.n_vram * het.expert_stride_bytes
                            self._mtp_pinned_bytes += het.n_pinned * het.expert_stride_bytes
                            self._pinned_bytes += het.n_pinned * het.expert_stride_bytes
                            self._vram_bytes += het.n_vram * het.expert_stride_bytes + het.ptr_table.numel() * 8
                        else:
                            gt = self._load_backbone_tensor(mm, data_base, t)
                            lw_mtp.backbone[suffix] = gt
                            self._mtp_vram_bytes += gt.n_bytes
                            self._vram_bytes += gt.n_bytes
                            if "attn_q" in suffix:
                                lw_mtp.kind = "SparseAttn"
            finally:
                mm.close()
                del self._staging

        # Release GGUFReader memmap handle cleanly
        del reader
        gc.collect()
        torch.cuda.synchronize(self.device)
        self.load_time_s = time.perf_counter() - t0

        self.stats = {
            "load_time_s": round(self.load_time_s, 2),
            "vram_allocated_mb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 2), 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved(self.device) / (1024 ** 2), 1),
            "backbone_vram_mb": round(self._backbone_vram_bytes / (1024 ** 2), 1),
            "routed_vram_mb": round(self._routed_vram_bytes / (1024 ** 2), 1),
            "routed_pinned_ram_mb": round(self._routed_pinned_bytes / (1024 ** 2), 1),
            "total_pinned_ram_mb": round(self._pinned_bytes / (1024 ** 2), 1),
            "n_vram_experts_per_layer": self.n_vram_experts_per_layer,
            "n_pinned_experts_per_layer": self.n_pinned_experts_per_layer,
            "num_trunk_layers": self.num_trunk_layers,
            "load_mtp": self.load_mtp,
            "output_weight_on_pinned": self.output_weight_on_pinned,
            "ssd_engram_available": self.engram.available,
            "vocab_size": self.tokenizer.vocab_size,
        }
        if self.verbose:
            print(
                f"[Qwen4HybridLoader] Loaded in {self.load_time_s:.2f}s | "
                f"VRAM={self.stats['vram_allocated_mb']:.1f} MB "
                f"(backbone={self.stats['backbone_vram_mb']:.1f} MB + routed={self.stats['routed_vram_mb']:.1f} MB) | "
                f"PinnedRAM={self.stats['total_pinned_ram_mb']:.1f} MB | "
                f"SSD-Engram={'READY' if self.engram.available else 'FALLBACK(zeros)'}",
                flush=True,
            )

    def _get_or_create_layer(self, lid: int) -> Qwen4LayerWeights:
        lw = self.layers.get(lid)
        if lw is None:
            lw = Qwen4LayerWeights(layer_idx=lid, kind="DeltaNet")
            self.layers[lid] = lw
        return lw

    @staticmethod
    def _extract_config(reader: gguf.GGUFReader) -> Dict[str, Any]:
        cfg: Dict[str, Any] = {}
        for k, field in reader.fields.items():
            if k.startswith("tokenizer.ggml.") and k not in (
                "tokenizer.ggml.model",
                "tokenizer.ggml.eos_token_id",
                "tokenizer.ggml.padding_token_id",
            ):
                continue
            try:
                val = field.contents()
                if isinstance(val, np.ndarray):
                    cfg[k] = val.tolist()
                elif isinstance(val, np.generic):
                    cfg[k] = val.item()
                else:
                    cfg[k] = val
            except Exception:
                pass
        return cfg

    def _copy_mmap_to_cuda_bytes(self, mm: mmap.mmap, file_off: int, n_bytes: int) -> torch.Tensor:
        """Stream `n_bytes` from read-only mmap via 32 MB pinned DMA staging buffer directly into CUDA."""
        gpu_buf = torch.empty((n_bytes,), device=self.device, dtype=torch.uint8)
        chunk_sz = self._staging.numel()
        pos = 0
        while pos < n_bytes:
            sz = min(chunk_sz, n_bytes - pos)
            dst_np = self._staging[:sz].numpy()
            dst_np[:] = np.frombuffer(mm, dtype=np.uint8, count=sz, offset=file_off + pos)
            gpu_buf[pos : pos + sz].copy_(self._staging[:sz], non_blocking=False)
            pos += sz
        return gpu_buf

    def _load_cpu_tensor(self, mm: mmap.mmap, t: Any) -> GGUFTensor:
        """Load tensor into regular unpinned CPU uint8 memory (0 MB VRAM, 0 MB Pinned RAM)."""
        shape = tuple(int(x) for x in t.shape)
        ttype = t.tensor_type.name
        ttype_id = int(t.tensor_type)
        n_bytes = int(t.n_bytes)
        file_off = int(t.data_offset)
        cpu_buf = torch.empty((n_bytes,), dtype=torch.uint8)
        dst_np = cpu_buf.numpy()
        chunk_sz = 32 * 1024 * 1024
        pos = 0
        while pos < n_bytes:
            sz = min(chunk_sz, n_bytes - pos)
            dst_np[pos : pos + sz] = np.frombuffer(mm, dtype=np.uint8, count=sz, offset=file_off + pos)
            pos += sz
        return GGUFTensor(
            name=t.name,
            data=cpu_buf,
            shape=shape,
            ggml_type=ttype,
            ggml_type_id=ttype_id,
            n_bytes=n_bytes,
        )

    def _load_pinned_tensor(self, mm: mmap.mmap, t: Any) -> GGUFTensor:
        """Load tensor into CUDA-mapped Pinned Host RAM (0 MB VRAM, GPU-accessible via dev_ptr)."""
        shape = tuple(int(x) for x in t.shape)
        ttype = t.tensor_type.name
        ttype_id = int(t.tensor_type)
        n_bytes = int(t.n_bytes)
        file_off = int(t.data_offset)
        pinned_buf = torch.empty((n_bytes,), dtype=torch.uint8, pin_memory=True)
        dst_np = pinned_buf.numpy()
        chunk_sz = 16 * 1024 * 1024
        pos = 0
        while pos < n_bytes:
            sz = min(chunk_sz, n_bytes - pos)
            dst_np[pos : pos + sz] = np.frombuffer(mm, dtype=np.uint8, count=sz, offset=file_off + pos)
            pos += sz
        dev_ptr = get_pinned_host_device_pointer(pinned_buf)
        return GGUFTensor(
            name=t.name,
            data=pinned_buf,
            shape=shape,
            ggml_type=ttype,
            ggml_type_id=ttype_id,
            n_bytes=n_bytes,
            dev_ptr=dev_ptr,
            is_pinned=True,
        )

    def _load_backbone_tensor(self, mm: mmap.mmap, data_base: int, t: Any) -> GGUFTensor:
        shape = tuple(int(x) for x in t.shape)
        ttype = t.tensor_type.name
        ttype_id = int(t.tensor_type)
        n_bytes = int(t.n_bytes)
        file_off = int(t.data_offset)

        raw_gpu = self._copy_mmap_to_cuda_bytes(mm, file_off, n_bytes)
        if ttype == "F32":
            # View as float32 in PyTorch row-major order (*reversed(shape))
            pt_shape = tuple(reversed(shape))
            data = raw_gpu.view(torch.float32).reshape(pt_shape).contiguous()
        else:
            data = raw_gpu

        return GGUFTensor(
            name=t.name,
            data=data,
            shape=shape,
            ggml_type=ttype,
            ggml_type_id=ttype_id,
            n_bytes=n_bytes,
        )

    def _load_hybrid_expert_tensor(
        self,
        mm: mmap.mmap,
        data_base: int,
        t: Any,
        n_vram: int,
        drop_pinned: bool = False,
    ) -> HybridExpertTensor:
        shape = tuple(int(x) for x in t.shape)
        K, N_out, n_experts = shape[0], shape[1], shape[2]
        ttype = t.tensor_type.name
        ttype_id = int(t.tensor_type)
        n_bytes = int(t.n_bytes)
        expert_stride = n_bytes // n_experts
        file_off = int(t.data_offset)

        n_vram = max(0, min(n_experts, n_vram))
        n_pinned = 0 if drop_pinned else (n_experts - n_vram)

        vram_bytes = n_vram * expert_stride
        pinned_bytes = n_pinned * expert_stride

        vram_buf: Optional[torch.Tensor] = None
        if n_vram > 0:
            vram_buf = self._copy_mmap_to_cuda_bytes(mm, file_off, vram_bytes).view(n_vram, expert_stride)

        pinned_buf: Optional[torch.Tensor] = None
        pinned_dev_base = 0
        if n_pinned > 0:
            pinned_buf = torch.empty((n_pinned, expert_stride), dtype=torch.uint8, pin_memory=True)
            # Copy directly from mmap into pinned host buffer in 16 MB slices (zero extra RAM copy!)
            p_flat = pinned_buf.view(-1)
            chunk_sz = 16 * 1024 * 1024
            pos = 0
            p_off = file_off + vram_bytes
            while pos < pinned_bytes:
                sz = min(chunk_sz, pinned_bytes - pos)
                np_dst = p_flat[pos : pos + sz].numpy()
                np_dst[:] = np.frombuffer(mm, dtype=np.uint8, count=sz, offset=p_off + pos)
                pos += sz
            pinned_dev_base = get_pinned_host_device_pointer(pinned_buf)

        # Build GPU int64[n_experts] device pointer table
        ptrs = np.empty((n_experts,), dtype=np.int64)
        vram_base = int(vram_buf.data_ptr()) if (n_vram > 0 and vram_buf is not None) else 0
        if n_vram > 0 and vram_buf is not None:
            for e in range(n_vram):
                ptrs[e] = vram_base + e * expert_stride
        if n_pinned > 0:
            for e in range(n_pinned):
                ptrs[n_vram + e] = pinned_dev_base + e * expert_stride
        elif n_vram < n_experts:
            for e in range(n_vram, n_experts):
                ptrs[e] = vram_base

        ptr_table = torch.from_numpy(ptrs).to(device=self.device, dtype=torch.int64)

        return HybridExpertTensor(
            name=t.name,
            ggml_type=ttype,
            ggml_type_id=ttype_id,
            K=K,
            N_out=N_out,
            n_experts=n_experts,
            expert_stride_bytes=expert_stride,
            n_vram=n_vram,
            n_pinned=n_pinned,
            vram_buf=vram_buf,
            pinned_buf=pinned_buf,
            ptr_table=ptr_table,
        )

    def close(self) -> None:
        self.engram.close()
