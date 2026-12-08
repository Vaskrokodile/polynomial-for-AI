import os
import time

# Strict guardrail: NEVER write anything to C:
os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HUGGINGFACE_HUB_CACHE"] = r"E:\hf_cache\hub"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TMP"] = r"E:\tmp"
os.environ["TEMP"] = r"E:\tmp"
os.makedirs(r"E:\hf_cache\hub", exist_ok=True)
os.makedirs(r"E:\tmp", exist_ok=True)
os.makedirs(r"E:\models\Qwen4-35B-A3B-UD-IQ2_S", exist_ok=True)

from huggingface_hub import hf_hub_download

REPO_ID = "unsloth/Qwen4-35B-A3B-GGUF"
LOCAL_DIR = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S"
TARGET = "UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf"


def main():
    t0 = time.time()
    print(f"[DOWNLOAD HTTP (no-xet)] Starting {TARGET} -> {LOCAL_DIR}", flush=True)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=TARGET,
        local_dir=LOCAL_DIR,
        cache_dir=r"E:\hf_cache\hub",
    )
    sz_gb = os.path.getsize(path) / (1024 ** 3)
    dt = time.time() - t0
    mbps = (os.path.getsize(path) / (1024 ** 2)) / max(dt, 1e-3)
    print(f"[DONE] {TARGET}: {sz_gb:.2f} GB in {dt:.1f}s ({mbps:.1f} MB/s) -> {path}", flush=True)


if __name__ == "__main__":
    main()
