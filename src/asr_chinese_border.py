"""
Primary Chinese Border-Dialect ASR Backend (Approach B: Qwen3-ASR-0.6B INT8).

Uses Qwen/Qwen3-ASR-0.6B exported via k2-fsa/sherpa-onnx INT8 ONNX
for 100% air-gapped execution on Jetson Orin Nano Super (CUDA EP) or CPU.
Covers 30 languages + 22 Chinese dialects (incl. Sichuan, Yunnan, Gansu, Ningxia,
Shaanxi, Guizhou, Henan, Cantonese, Wu, Minnan).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_QWEN3_ASR_DIR = Path("models/asr/qwen3-asr-0.6B-int8")
BORDER_HOTWORDS = "哨所,实控线,实际控制线,铁丝网,巡逻,前推,后撤,无人机,地堡,掩体,印军"


@dataclass
class BorderAsrOutcome:
    accepted: bool
    text: str
    backend: str
    reason: str = ""


def _resolve_file(root: Path, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        hits = list(root.rglob(rel))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Missing expected Qwen3-ASR file ({candidates}) under {root}")


def _resolve_tokenizer_dir(root: Path) -> Path:
    for tok_json in root.rglob("tokenizer.json"):
        return tok_json.parent
    for tok_cfg in root.rglob("tokenizer_config.json"):
        return tok_cfg.parent
    raise FileNotFoundError(f"Missing Qwen3 tokenizer directory under {root}")


class ChineseBorderASR:
    """Air-gapped Qwen3-ASR-0.6B INT8 wrapper via sherpa-onnx."""

    backend_name = "qwen3-asr-0.6b-int8"

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        provider: str = "cpu",
        num_threads: int = 4,
        hotwords: str = BORDER_HOTWORDS,
        max_new_tokens: int = 128,
    ):
        import sherpa_onnx

        root = Path(model_dir) if model_dir else DEFAULT_QWEN3_ASR_DIR
        if not root.exists():
            raise FileNotFoundError(f"Offline Qwen3-ASR directory not found: {root}")

        conv_frontend = _resolve_file(root, ("conv_frontend.onnx",))
        encoder = _resolve_file(root, ("encoder.int8.onnx", "encoder.onnx"))
        decoder = _resolve_file(root, ("decoder.int8.onnx", "decoder.onnx"))
        tokenizer = _resolve_tokenizer_dir(root)

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_qwen3_asr(
            conv_frontend=str(conv_frontend),
            encoder=str(encoder),
            decoder=str(decoder),
            tokenizer=str(tokenizer),
            hotwords=hotwords,
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=128,
            provider=provider,
            max_total_len=512,
            max_new_tokens=max_new_tokens,
            temperature=1e-6,
            top_p=0.8,
        )

    def transcribe(self, audio_16k: np.ndarray, sr: int = 16000) -> BorderAsrOutcome:
        stream = self.recognizer.create_stream()
        stream.set_option("language", "Chinese")
        stream.accept_waveform(sr, np.asarray(audio_16k, dtype=np.float32))
        self.recognizer.decode_stream(stream)
        text = (stream.result.text or "").strip()
        if not text:
            return BorderAsrOutcome(False, "", self.backend_name, "empty_asr_output")
        return BorderAsrOutcome(True, text, self.backend_name, "ok")
