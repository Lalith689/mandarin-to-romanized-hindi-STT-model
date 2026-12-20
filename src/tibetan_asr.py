"""
Air-gapped Tibetan ASR via CTranslate2 INT8 Whisper (openpecha/op-whisper_small-ft-v2) + pyewts.

Expects pre-staged local CT2 directory at models/asr/tibetan-whisper-small-ct2-int8/
so runtime never touches Hugging Face or PyTorch transformers weights over the network.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from src.border_gates import check_tibetan_gate

DEFAULT_TIBETAN_CT2_DIR = Path("models/asr/tibetan-whisper-small-ct2-int8")


@dataclass
class TibetanOutcome:
    accepted: bool
    text: str
    raw_wylie: str
    reason: str = ""


class TibetanWhisperCT2:
    """Offline CTranslate2 Whisper runner for spoken Tibetan (bo)."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_TIBETAN_CT2_DIR,
        device: str = "auto",
        compute_type: str = "int8",
        beam_size: int = 1,
    ):
        import ctranslate2
        import pyewts
        import transformers

        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.bin").exists():
            raise FileNotFoundError(f"Offline Tibetan CT2 model not found: {self.model_dir}")

        resolved_device = device
        if device == "auto":
            resolved_device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"

        self.beam_size = beam_size
        self.wylie = pyewts.pyewts()
        self.processor = transformers.WhisperProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True
        )
        self.model = ctranslate2.Whisper(
            str(self.model_dir),
            device=resolved_device,
            compute_type=compute_type,
        )
        # SOT prompt without forcing English so OpenPecha Wylie fine-tune decodes naturally
        self._prompt_ids = [self.processor.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")]

    def transcribe(self, audio_16k: np.ndarray) -> TibetanOutcome:
        import ctranslate2

        feats = self.processor.feature_extractor(
            np.asarray(audio_16k, dtype=np.float32),
            sampling_rate=16000,
            return_tensors="np",
        ).input_features
        storage = ctranslate2.StorageView.from_array(feats)
        results = self.model.generate(
            storage,
            prompts=[self._prompt_ids],
            beam_size=self.beam_size,
            max_length=128,
        )
        token_ids = results[0].sequences_ids[0]
        raw_wylie = self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        clean_wylie = raw_wylie.replace("_", " ").strip()
        text = self.wylie.toUnicode(clean_wylie).strip() if clean_wylie else ""
        ok, reason = check_tibetan_gate(text, min_ratio=0.55, min_chars=2)
        if not ok:
            return TibetanOutcome(False, text, clean_wylie, f"tibetan_{reason}")
        return TibetanOutcome(True, text, clean_wylie, "ok")
