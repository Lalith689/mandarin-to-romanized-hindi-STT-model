"""
One-command downloader for the offline speech, denoising, separation, and translation weights.
GitHub rejects binary weights >100 MB, so run this script after cloning:

  python download_models.py                  # Core CPU / ESP32 / Jetson stack (~1.1 GB)
  python download_models.py --with-qwen      # Also pull Qwen2.5-0.5B-Instruct (~950 MB)
  python download_models.py --with-gpu-asr   # Also pull ASLP-lab/CN-MultiDialect-ASR (~4.4 GB)
  python download_models.py --all            # Pull everything
"""

import argparse
import os
import shutil
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent

VAD_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
DENOISER_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/dpdfnet4.onnx"
SENSEVOICE_TAR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2"
)
MOSSFORMER_URL = (
    "https://huggingface.co/LaToucheCarre/"
    "LaToucheCarre-Reunions-Separation-MossFormer2-SS-16K-FP32-ONNX/"
    "resolve/main/latouchecarre-mossformer2-ss-16k-fp32.onnx"
)
NLLB_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
QWEN_CONTEXT_REPO = "Qwen/Qwen2.5-0.5B-Instruct"
GPU_MULTIDIALECT_REPO = "ASLP-lab/CN-MultiDialect-ASR"


def _download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 1024:
        print(f"[SKIP] Already exists: {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[*] Downloading {url} -> {dest.relative_to(ROOT)}")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    print(f"[+] Saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")


def _download_sensevoice(dest_dir: Path) -> None:
    model_file = dest_dir / "model.int8.onnx"
    tokens_file = dest_dir / "tokens.txt"
    if model_file.is_file() and tokens_file.is_file():
        print(f"[SKIP] Already exists: {model_file.relative_to(ROOT)}")
        return
    dest_dir.mkdir(parents=True, exist_ok=True)
    archive = dest_dir / "sensevoice.tar.bz2"
    _download_file(SENSEVOICE_TAR_URL, archive)
    print("[*] Extracting SenseVoice INT8 ONNX weights...")
    with tarfile.open(archive, "r:bz2") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name in ("model.int8.onnx", "tokens.txt"):
                src = tf.extractfile(member)
                if src is not None:
                    with open(dest_dir / name, "wb") as out:
                        shutil.copyfileobj(src, out)
    archive.unlink(missing_ok=True)
    print("[+] SenseVoice ready.")


def _snapshot_hf(repo_id: str, dest_dir: Path, sentinel: str) -> None:
    if (dest_dir / sentinel).is_file():
        print(f"[SKIP] Already exists: {(dest_dir / sentinel).relative_to(ROOT)}")
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Downloading Hugging Face repo {repo_id} -> {dest_dir.relative_to(ROOT)}")
    snapshot_download(repo_id=repo_id, local_dir=str(dest_dir))
    print(f"[+] Ready: {repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download offline ASR/NMT/Denoiser models")
    parser.add_argument("--with-qwen", action="store_true", help="Download Qwen2.5-0.5B context normalizer")
    parser.add_argument("--with-gpu-asr", action="store_true", help="Download ASLP-lab/CN-MultiDialect-ASR (4.5 GB)")
    parser.add_argument("--all", action="store_true", help="Download all models (core + qwen + gpu-asr)")
    args = parser.parse_args()

    _download_file(VAD_URL, ROOT / "models/vad/silero_vad.onnx")
    _download_file(DENOISER_URL, ROOT / "models/denoiser/dpdfnet4.onnx")
    _download_sensevoice(ROOT / "models/sensevoice")
    _download_file(MOSSFORMER_URL, ROOT / "models/separator/mossformer2_ss_16k.onnx")
    _snapshot_hf(NLLB_REPO, ROOT / "models/nllb-ct2-int8", "model.bin")

    if args.with_qwen or args.all:
        _snapshot_hf(QWEN_CONTEXT_REPO, ROOT / "models/qwen2.5-0.5b", "model.safetensors")

    if args.with_gpu_asr or args.all:
        _snapshot_hf(GPU_MULTIDIALECT_REPO, ROOT / "models/cn-multidialect-asr", "model.safetensors")

    print("\n[+] Model setup complete.")


if __name__ == "__main__":
    main()
