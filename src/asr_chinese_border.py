"""
Primary Chinese Border-Dialect ASR Backend (Approach A: Fun-ASR-Nano-2512 INT8).

Uses FunAudioLLM/Fun-ASR-Nano-2512 exported via k2-fsa/sherpa-onnx INT8 ONNX
for 100% air-gapped execution on Jetson Orin Nano Super (CUDA EP) or CPU.
Covers 7 Chinese dialect groups + 26 regional accents (incl. Sichuan, Yunnan, Guizhou, Shaanxi, Henan).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_FUNASR_NANO_DIR = Path("models/asr/funasr-nano-int8")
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
    raise FileNotFoundError(f"Missing expected FunASR-Nano file ({candidates}) under {root}")


def _resolve_tokenizer_dir(root: Path) -> Path:
    for tok_json in root.rglob("tokenizer.json"):
        return tok_json.parent
    for tok_cfg in root.rglob("tokenizer_config.json"):
        return tok_cfg.parent
    raise FileNotFoundError(f"Missing Qwen3 tokenizer directory under {root}")


class ChineseBorderASR:
    """Air-gapped Fun-ASR-Nano-2512 INT8 wrapper via sherpa-onnx."""

    backend_name = "funasr-nano-2512-int8"

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        provider: str = "cpu",
        num_threads: int = 4,
        hotwords: str = BORDER_HOTWORDS,
        max_new_tokens: int = 128,
    ):
        import sherpa_onnx

        root = Path(model_dir) if model_dir else DEFAULT_FUNASR_NANO_DIR
        if not root.exists():
            raise FileNotFoundError(f"Offline Fun-ASR-Nano directory not found: {root}")

        encoder_adaptor = _resolve_file(root, ("encoder_adaptor.int8.onnx", "encoder_adaptor.onnx"))
        llm = _resolve_file(root, ("llm.int8.onnx", "llm.onnx"))
        embedding = _resolve_file(root, ("embedding.int8.onnx", "embedding.onnx"))
        tokenizer = _resolve_tokenizer_dir(root)

        self.recognizer = sherpa_onnx.OfflineRecognizer.from_funasr_nano(
            encoder_adaptor=str(encoder_adaptor),
            llm=str(llm),
            embedding=str(embedding),
            tokenizer=str(tokenizer),
            num_threads=num_threads,
            provider=provider,
            language="中文",
            itn=True,
            hotwords=hotwords,
            max_new_tokens=max_new_tokens,
            temperature=1e-6,
        )

    def transcribe(self, audio_16k: np.ndarray, sr: int = 16000) -> BorderAsrOutcome:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(sr, np.asarray(audio_16k, dtype=np.float32))
        self.recognizer.decode_stream(stream)
        text = (stream.result.text or "").strip()
        if not text:
            return BorderAsrOutcome(False, "", self.backend_name, "empty_asr_output")
        return BorderAsrOutcome(True, text, self.backend_name, "ok")
