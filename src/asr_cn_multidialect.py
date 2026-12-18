"""
GPU-accelerated Chinese & Multi-Dialect ASR module using ASLP-lab/CN-MultiDialect-ASR
(adapted from Qwen3-ASR-1.7B, covering Mandarin, Cantonese, and 18 Chinese dialects).

Designed to run in `.venv-gpu` on an 8 GB VRAM NVIDIA GPU using torch.bfloat16,
while keeping `.venv` (CPU SenseVoice pipeline) completely untouched.
"""

import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from qwen_asr import Qwen3ASRModel

ALLOWED_CHINESE_LANGS = {
    "",
    "chinese",
    "cantonese",
    "yue",
    "zh",
    "mandarin",
    "wuu",
    "nan",
    "hak",
    "minnan",
}

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[\u0900-\u097f\uac00-\ud7af\u3040-\u30ff\u0600-\u06ff\u0400-\u04ff]"
)
_LATIN_RE = re.compile(r"[A-Za-z]")


def lang_to_sensevoice_tag(lang: str) -> str:
    """Maps Qwen3-ASR language names to SenseVoice-style tags for compatibility."""
    norm = (lang or "").strip().lower()
    if norm in ("chinese", "mandarin", "zh"):
        return "<|zh|>"
    if norm in ("cantonese", "yue"):
        return "<|yue|>"
    return lang.strip()


def is_chinese_or_dialect(text: str, lang: str = "") -> bool:
    """
    Strict Chinese + Chinese-dialect whitelist filter.
    Rejects English, Hindi, Japanese, Korean, European/other languages, and pure punctuation.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    lang_norm = (lang or "").strip().lower()
    if lang_norm and lang_norm not in ALLOWED_CHINESE_LANGS:
        return False

    cjk_count = len(_CJK_RE.findall(cleaned))
    if cjk_count == 0:
        return False

    # Reject Hindi/Devanagari, Korean Hangul, Japanese Kana, Arabic, or Cyrillic output
    if _FOREIGN_SCRIPT_RE.search(cleaned):
        return False

    latin_count = len(_LATIN_RE.findall(cleaned))
    # Allow brief technical acronyms inside Chinese sentences (e.g. UAV/GPS), reject English sentences
    if latin_count > cjk_count and not (cjk_count >= 4 and latin_count <= 4):
        return False

    return True


def _resolve_dtype(dtype: Union[str, torch.dtype], device: str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype).strip().lower()
    if not str(device).startswith("cuda"):
        return torch.float32
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16", "half"):
        return torch.float16
    return torch.float32


def _wav_duration_sec(path: str) -> float:
    try:
        import soundfile as sf

        info = sf.info(path)
        return round(float(info.frames) / float(info.samplerate), 2) if info.samplerate else 0.0
    except Exception:
        try:
            import scipy.io.wavfile as wavfile

            sr, samples = wavfile.read(path)
            return round(len(samples) / float(sr), 2) if sr else 0.0
        except Exception:
            return 0.0


class CNMultiDialectASR:
    """Wrapper around Qwen3ASRModel for ASLP-lab/CN-MultiDialect-ASR on 8 GB VRAM GPUs."""

    def __init__(
        self,
        model_path: str = "models/cn-multidialect-asr",
        device: str = "cuda:0",
        dtype: Union[str, torch.dtype] = "bfloat16",
        max_inference_batch_size: int = 4,
        max_new_tokens: int = 256,
        force_language: Optional[str] = None,
    ):
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested for CNMultiDialectASR, but torch.cuda.is_available() is False. "
                "Make sure you are running with .venv-gpu\\Scripts\\python.exe."
            )

        abs_local = os.path.abspath(model_path)
        resolved_source = abs_local if os.path.isdir(abs_local) else model_path
        torch_dtype = _resolve_dtype(dtype, device)

        self.model_path = resolved_source
        self.device = device
        self.dtype = torch_dtype
        self.force_language = force_language

        print(f"[*] Loading CN-MultiDialect-ASR from '{resolved_source}' ({device}, {torch_dtype})...")
        t0 = time.perf_counter()
        self.model = Qwen3ASRModel.from_pretrained(
            resolved_source,
            dtype=torch_dtype,
            device_map=device,
            max_inference_batch_size=max_inference_batch_size,
            max_new_tokens=max_new_tokens,
        )
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        self.load_time_sec = round(time.perf_counter() - t0, 2)
        vram = self.get_vram_stats()
        print(
            f"[+] CN-MultiDialect-ASR Ready in {self.load_time_sec}s | "
            f"VRAM Allocated: {vram.get('allocated_mb', 0):.0f} MB / "
            f"Total: {vram.get('total_mb', 0):.0f} MB"
        )

    def get_vram_stats(self) -> Dict[str, float]:
        if not torch.cuda.is_available() or not str(self.device).startswith("cuda"):
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "max_allocated_mb": 0.0, "free_mb": 0.0, "total_mb": 0.0}
        idx = 0
        if ":" in str(self.device):
            try:
                idx = int(str(self.device).split(":")[1])
            except ValueError:
                idx = 0
        free_b, total_b = torch.cuda.mem_get_info(idx)
        mb = 1024.0 * 1024.0
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(idx) / mb, 1),
            "reserved_mb": round(torch.cuda.memory_reserved(idx) / mb, 1),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated(idx) / mb, 1),
            "free_mb": round(free_b / mb, 1),
            "total_mb": round(total_b / mb, 1),
        }

    def _prepare_audio(
        self, audio_data: Union[np.ndarray, str], sample_rate: int = 16000
    ) -> Tuple[Union[str, Tuple[np.ndarray, int]], float]:
        if isinstance(audio_data, str):
            return audio_data, _wav_duration_sec(audio_data)

        samples = np.asarray(audio_data, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        samples = np.ascontiguousarray(samples.reshape(-1), dtype=np.float32)
        if samples.size > 0:
            max_abs = float(np.max(np.abs(samples)))
            if max_abs > 1.5:
                samples = samples / 32768.0
            samples = np.clip(samples, -1.0, 1.0)
        dur = round(len(samples) / float(sample_rate), 2) if sample_rate else 0.0
        return (samples, int(sample_rate)), dur

    def transcribe(
        self,
        audio_data: Union[np.ndarray, str],
        sample_rate: int = 16000,
        context: str = "",
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Transcribes speech from numpy float32 array or audio file path.
        Uses language auto-detection by default (`language=None`) so non-Chinese
        speech can be strictly filtered out downstream.
        """
        prepared, dur = self._prepare_audio(audio_data, sample_rate=sample_rate)
        target_lang = self.force_language if language is None else language
        with torch.inference_mode():
            results = self.model.transcribe(
                audio=prepared,
                context=context,
                language=target_lang,
            )
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

        item = results[0] if results else None
        text = (getattr(item, "text", "") or "").strip()
        lang = (getattr(item, "language", "") or "").strip()

        return {
            "text": text,
            "lang": lang,
            "lang_tag": lang_to_sensevoice_tag(lang),
            "event": "",
            "emotion": "",
            "duration_sec": dur,
            "sample_rate": sample_rate,
            "is_chinese": is_chinese_or_dialect(text, lang),
        }

    def transcribe_batch(
        self,
        audio_list: List[Union[np.ndarray, str]],
        sample_rate: int = 16000,
        context: str = "",
        language: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not audio_list:
            return []
        prepared_list = []
        durations = []
        for a in audio_list:
            prep, dur = self._prepare_audio(a, sample_rate=sample_rate)
            prepared_list.append(prep)
            durations.append(dur)

        target_lang = self.force_language if language is None else language
        with torch.inference_mode():
            results = self.model.transcribe(
                audio=prepared_list,
                context=context,
                language=target_lang,
            )
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()

        out: List[Dict[str, Any]] = []
        for item, dur in zip(results, durations):
            text = (getattr(item, "text", "") or "").strip()
            lang = (getattr(item, "language", "") or "").strip()
            out.append(
                {
                    "text": text,
                    "lang": lang,
                    "lang_tag": lang_to_sensevoice_tag(lang),
                    "event": "",
                    "emotion": "",
                    "duration_sec": dur,
                    "sample_rate": sample_rate,
                    "is_chinese": is_chinese_or_dialect(text, lang),
                }
            )
        return out
