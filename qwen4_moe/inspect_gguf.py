import json
import os
import glob
from collections import defaultdict
import numpy as np
import gguf

MODEL_DIR = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S"
OUT_JSON = r"E:\polynomial-for-AI\qwen4_moe\gguf_inspection.json"


def safe_val(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")[:120]
    if isinstance(v, np.ndarray):
        if v.size <= 16:
            return v.tolist()
        return f"<ndarray shape={v.shape} dtype={v.dtype}>"
    if isinstance(v, list):
        if len(v) <= 16:
            return [safe_val(x) for x in v]
        return f"<list len={len(v)} sample={v[:4]}>"
    return v


def classify_tensor(name: str, file_base: str) -> str:
    nl = name.lower()
    if "mtp" in file_base.lower() or "mtp" in nl:
        return "mtp"
    if "engram" in nl or "ngram" in nl or "00002-of-00002" in file_base.lower():
        return "engram_ssd"
    if "exps" in nl or "expert" in nl:
        if "shexp" in nl or "shared" in nl:
            return "shared_expert"
        return "routed_experts"
    if "ffn_gate_inp" in nl or "router" in nl:
        return "router"
    if "token_embd" in nl:
        return "token_embd"
    if "output.weight" in nl or nl == "output.weight" or "lm_head" in nl:
        return "lm_head"
    if "ssm" in nl or "deltanet" in nl or "conv" in nl:
        return "deltanet"
    if "attn" in nl or "indexer" in nl or "sparse" in nl:
        return "sparse_attn"
    if "norm" in nl:
        return "norms"
    return "other_backbone"


def inspect_file(path: str):
    reader = gguf.GGUFReader(path, "r")
    file_base = os.path.basename(path)
    meta = {}
    for k, field in reader.fields.items():
        if k.startswith("tokenizer.ggml.") and k not in (
            "tokenizer.ggml.model",
            "tokenizer.ggml.bos_token_id",
            "tokenizer.ggml.eos_token_id",
            "tokenizer.ggml.padding_token_id",
        ):
            continue
        try:
            parts = field.parts
            val = field.contents()
            meta[k] = safe_val(val)
        except Exception as e:
            meta[k] = f"<err: {e}>"

    by_cat_bytes = defaultdict(int)
    by_cat_count = defaultdict(int)
    by_type_bytes = defaultdict(int)
    by_type_count = defaultdict(int)
    tensors_sample = []
    layer_patterns = {}

    total_bytes = 0
    for t in reader.tensors:
        tname = t.name
        tshape = [int(x) for x in t.shape]
        ttype = t.tensor_type.name
        nbytes = int(t.n_bytes)
        total_bytes += nbytes
        cat = classify_tensor(tname, file_base)
        by_cat_bytes[cat] += nbytes
        by_cat_count[cat] += 1
        by_type_bytes[ttype] += nbytes
        by_type_count[ttype] += 1

        # Record representative tensors (non-blk, blk.0, blk.1, blk.2, blk.3, blk.4)
        if not tname.startswith("blk.") or any(tname.startswith(f"blk.{i}.") for i in (0, 1, 2, 3, 4)):
            tensors_sample.append({
                "name": tname,
                "shape": tshape,
                "type": ttype,
                "n_bytes": nbytes,
                "data_offset": int(t.data_offset),
                "category": cat,
            })

        # Track per-layer summary
        if tname.startswith("blk."):
            parts = tname.split(".")
            lid = int(parts[1])
            suffix = ".".join(parts[2:])
            if lid not in layer_patterns:
                layer_patterns[lid] = {"bytes": 0, "routed_bytes": 0, "types": set(), "has_ssm": False, "has_attn_q": False, "has_engram": False}
            layer_patterns[lid]["bytes"] += nbytes
            if cat == "routed_experts":
                layer_patterns[lid]["routed_bytes"] += nbytes
            layer_patterns[lid]["types"].add(ttype)
            if "ssm" in suffix:
                layer_patterns[lid]["has_ssm"] = True
            if "attn_q" in suffix:
                layer_patterns[lid]["has_attn_q"] = True
            if "engram" in suffix or "ngram" in suffix:
                layer_patterns[lid]["has_engram"] = True

    layer_summary = {}
    for lid in sorted(layer_patterns.keys()):
        lp = layer_patterns[lid]
        layer_summary[str(lid)] = {
            "total_mb": round(lp["bytes"] / (1024 ** 2), 2),
            "routed_mb": round(lp["routed_bytes"] / (1024 ** 2), 2),
            "types": sorted(list(lp["types"])),
            "kind": "DeltaNet" if lp["has_ssm"] else ("SparseAttn" if lp["has_attn_q"] else "Other"),
            "has_engram": lp["has_engram"],
        }

    return {
        "file": path,
        "size_gb": round(os.path.getsize(path) / (1024 ** 3), 3),
        "tensor_count": len(reader.tensors),
        "total_tensor_gb": round(total_bytes / (1024 ** 3), 3),
        "data_offset": int(reader.data_offset),
        "meta": meta,
        "by_category_gb": {k: round(v / (1024 ** 3), 4) for k, v in sorted(by_cat_bytes.items())},
        "by_category_count": dict(sorted(by_cat_count.items())),
        "by_type_gb": {k: round(v / (1024 ** 3), 4) for k, v in sorted(by_type_bytes.items())},
        "by_type_count": dict(sorted(by_type_count.items())),
        "sample_tensors": tensors_sample,
        "layer_summary": layer_summary,
    }


def main():
    gguf_files = sorted(glob.glob(os.path.join(MODEL_DIR, "**", "*.gguf"), recursive=True))
    if not gguf_files:
        print(f"No GGUF files found under {MODEL_DIR}")
        return
    report = {}
    for p in gguf_files:
        print(f"Inspecting {p} ...", flush=True)
        info = inspect_file(p)
        report[os.path.basename(p)] = info
        print(f"  Size: {info['size_gb']} GB | Tensors: {info['tensor_count']} ({info['total_tensor_gb']} GB)")
        print(f"  Categories (GB): {info['by_category_gb']}")
        print(f"  Quant Types (GB): {info['by_type_gb']}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full inspection to {OUT_JSON}")


if __name__ == "__main__":
    main()
