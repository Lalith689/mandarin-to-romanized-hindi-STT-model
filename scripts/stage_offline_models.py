"""
One-Time Online Staging Script for Approach B (jetson/qwen3-asr).

Run this ONCE while connected to internet (on PC before copying to Jetson, or on Jetson before
running deploy/jetson_setup_airgap.sh). After this completes, 100% of inference runs offline.

Staged models (~2.7 GB total):
  1. models/asr/qwen3-asr-0.6B-int8/          (~879 MB tar.bz2 -> Qwen3-ASR-0.6B INT8)
  2. models/asr/tibetan-whisper-small-ct2-int8 (~250 MB -> OpenPecha Whisper-Small CT2 INT8)
  3. models/lid/                              (~87 MB  -> VoxLingua107 ONNX)
  4. models/vad/silero_vad_v5.onnx            (~2.3 MB)
  5. models/denoiser/dpdfnet4.onnx            (~DPDFNet4 speech denoiser)
  6. models/mt/Hy-MT3-1.8B-Q4_K_M.gguf        (~1.35 GB -> Tencent Hy-MT3-1.8B GGUF)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tarfile
import urllib.request
from pathlib import Path

from src.security_offline import sha256_file

MODELS_DIR = Path("models")
QWEN3_ASR_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
)
VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad_v5.onnx"
)
DPDF_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/"
    "dpdfnet4.onnx"
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[=] Exists, skipping download: {dest}")
        return
    print(f"[*] Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)


def _extract_tar_bz2(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] Extracting {archive} -> {out_dir}")
    with tarfile.open(archive, "r:bz2") as tf:
        tf.extractall(out_dir)


def stage_all(skip_tibetan: bool = False) -> None:
    from huggingface_hub import hf_hub_download

    # 1. Qwen3-ASR-0.6B INT8
    asr_dir = MODELS_DIR / "asr" / "qwen3-asr-0.6B-int8"
    if not any(asr_dir.rglob("decoder.int8.onnx")):
        tar_path = MODELS_DIR / "_cache" / "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
        _download_file(QWEN3_ASR_URL, tar_path)
        _extract_tar_bz2(tar_path, asr_dir)

    # 2. Silero VAD v5 + DPDFNet4 Denoiser
    _download_file(VAD_URL, MODELS_DIR / "vad" / "silero_vad_v5.onnx")
    _download_file(DPDF_URL, MODELS_DIR / "denoiser" / "dpdfnet4.onnx")

    # 3. VoxLingua107 ONNX (87 MB)
    lid_dir = MODELS_DIR / "lid"
    lid_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("voxlingua107.onnx", "lang_map.json"):
        local = hf_hub_download("christopherthompson81/voxlingua107-lid-onnx", fn)
        shutil.copy2(local, lid_dir / fn)

    # 4. Hy-MT3-1.8B Q4_K_M GGUF (1.35 GB)
    mt_dir = MODELS_DIR / "mt"
    mt_dir.mkdir(parents=True, exist_ok=True)
    gguf_local = hf_hub_download("tencent/Hy-MT3-1.8B-GGUF", "Hy-MT3-1.8B-Q4_K_M.gguf")
    shutil.copy2(gguf_local, mt_dir / "Hy-MT3-1.8B-Q4_K_M.gguf")

    # 5. Tibetan Whisper-Small -> CTranslate2 INT8 (~250 MB)
    if not skip_tibetan:
        tib_dir = MODELS_DIR / "asr" / "tibetan-whisper-small-ct2-int8"
        if not (tib_dir / "model.bin").exists():
            print("[*] Converting openpecha/op-whisper_small-ft-v2 -> CTranslate2 INT8...")
            subprocess.run(
                [
                    "ct2-transformers-converter",
                    "--model", "openpecha/op-whisper_small-ft-v2",
                    "--output_dir", str(tib_dir),
                    "--quantization", "int8",
                    "--copy_files", "tokenizer_config.json", "vocab.json", "merges.txt",
                    "normalizer.json", "preprocessor_config.json", "special_tokens_map.json",
                    "--force",
                ],
                check=True,
            )

    # Write integrity manifest for offline verification
    tracked = [
        MODELS_DIR / "vad" / "silero_vad_v5.onnx",
        MODELS_DIR / "denoiser" / "dpdfnet4.onnx",
        MODELS_DIR / "lid" / "voxlingua107.onnx",
        MODELS_DIR / "lid" / "lang_map.json",
        MODELS_DIR / "mt" / "Hy-MT3-1.8B-Q4_K_M.gguf",
    ]
    if not skip_tibetan:
        tracked.append(MODELS_DIR / "asr" / "tibetan-whisper-small-ct2-int8" / "model.bin")
    sha_map = {str(p.relative_to(MODELS_DIR)).replace("\\", "/"): sha256_file(p) for p in tracked if p.exists()}
    manifest = {"branch": "jetson/qwen3-asr", "asr_backend": "qwen3-asr-0.6b-int8", "sha256": sha_map}
    (MODELS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[+] Staged air-gapped models/ bundle and SHA-256 manifest.json!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage air-gapped Jetson models (Qwen3-ASR-0.6B approach)")
    ap.add_argument("--skip-tibetan", action="store_true")
    args = ap.parse_args()
    stage_all(skip_tibetan=args.skip_tibetan)


if __name__ == "__main__":
    main()
