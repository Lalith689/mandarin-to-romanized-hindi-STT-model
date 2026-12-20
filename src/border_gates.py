"""
Strict India-China Border (LAC) Acoustic Gates, Language Router, and Anti-Hallucination Guards.

Combines:
- 120 Hz wind/handling high-pass filter & 200-3500 Hz human-speech band energy ratio
- Offline VoxLingua107 ONNX spoken LID strictly allowing ONLY:
    1) Chinese & Sino dialects (zh / yue)
    2) Tibetan (bo, toggleable via enable_tibetan=True)
  Explicitly blocks Nepali (ne), Assamese (as), Burmese (my), Hindi (hi), English (en),
  Japanese (ja), Korean (ko), Russian (ru), Urdu (ur), Bengali (bn), Punjabi (pa), etc.
- Han script & repeat-hallucination gates + Tibetan Unicode script gate
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np

DEFAULT_LID_MODEL = Path("models/lid/voxlingua107.onnx")
DEFAULT_LID_MAP = Path("models/lid/lang_map.json")

NOISE_EVENT_TAGS = {
    "<|BGM|>", "<|Applause|>", "<|Laughter|>", "<|Cry|>",
    "<|Sneeze|>", "<|Breath|>", "<|Cough|>", "<|Sing|>",
}

ALLOWED_CHINESE_ISOS: Set[str] = {"zh", "yue"}
ALLOWED_TIBETAN_ISOS: Set[str] = {"bo"}

# Strictly non-target languages (explicitly includes South/SE Asian & European langs)
BLOCKED_NON_TARGET_ISOS: Set[str] = {
    "hi", "en", "ne", "as", "my", "ur", "pa", "bn", "ta", "te", "kn", "ml", "mr", "gu",
    "ja", "ko", "ru", "ar", "fr", "de", "es", "it", "pt", "tr", "pl", "nl", "sv", "da",
    "no", "fi", "uk", "id", "ms", "tl", "vi", "th", "el", "cs", "ro", "hu", "fa", "dz",
}

_CJK_RANGE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_FOREIGN_SCRIPT_RE = re.compile(
    r"[A-Za-z\u0900-\u097f\u0980-\u09ff\u1000-\u109f\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff\u0400-\u04ff]"
)
_SINGLE_CHAR_FILLERS = set("啊嗯哦呃诶呀哈喂好行是的我")


def highpass_120hz(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """First-order IIR high-pass filter (~120 Hz cutoff) removing wind, thump, and fan hum."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < 4:
        return x
    rc = 1.0 / (2.0 * np.pi * 120.0)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, x.shape[0]):
        y[i] = alpha * (y[i - 1] + x[i] - x[i - 1])
    return y


def speech_band_energy_ratio(audio: np.ndarray, sr: int = 16000) -> float:
    """Return fraction of total FFT energy lying inside human voice core band (200-3500 Hz)."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < 64:
        return 0.0
    spec = np.fft.rfft(x * np.hanning(x.size))
    power = spec.real ** 2 + spec.imag ** 2
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sr))
    mask = (freqs >= 200.0) & (freqs <= 3500.0)
    return float(np.sum(power[mask]) / total)


def passes_acoustic_gate(
    audio: np.ndarray,
    sr: int = 16000,
    noise_floor_rms: float = 0.002,
    min_peak: float = 0.010,
    min_speech_ratio: float = 0.22,
) -> Tuple[bool, str]:
    """Reject silence, wind rumble, and non-voice electronic chirps before running ASR."""
    x = np.asarray(audio, dtype=np.float32)
    if x.size < int(0.25 * sr):
        return False, "too_short"
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    if peak < min_peak:
        return False, f"low_peak:{peak:.4f}"
    if rms < max(0.0025, noise_floor_rms * 1.15):
        return False, f"low_rms:{rms:.4f}"
    ratio = speech_band_energy_ratio(x, sr=sr)
    if ratio < min_speech_ratio:
        return False, f"low_speech_band:{ratio:.2f}"
    return True, "ok"


def _max_consecutive_char_run(text: str) -> int:
    if not text:
        return 0
    best, cur, prev = 1, 0, ""
    for ch in text:
        if ch.isspace():
            continue
        cur = cur + 1 if ch == prev else 1
        best = max(best, cur)
        prev = ch
    return best


def check_zh_gate(text: str, min_ratio: float = 0.70, min_chars: int = 2) -> Tuple[bool, float, str]:
    """Verify decoded text is genuine Chinese without foreign scripts or repeat hallucinations."""
    clean = (text or "").strip()
    if not clean:
        return False, 0.0, "empty_transcript"
    if _FOREIGN_SCRIPT_RE.search(clean):
        return False, 0.0, "foreign_script_detected"
    if _max_consecutive_char_run(clean) >= 4:
        return False, 0.0, "repeat_hallucination"

    chars = [c for c in clean if not c.isspace() and c not in "，。！？、；：,.!?;:「」『』"]
    if not chars:
        return False, 0.0, "no_letters"
    zh_chars = [c for c in chars if _CJK_RANGE.match(c)]
    if len(zh_chars) < min_chars:
        if len(zh_chars) == 1 and zh_chars[0] in _SINGLE_CHAR_FILLERS:
            return False, 0.0, "single_char_filler"
        return False, 0.0, f"too_few_han:{len(zh_chars)}"

    ratio = len(zh_chars) / float(len(chars))
    if ratio < min_ratio:
        return False, ratio, f"low_han_ratio:{ratio:.2f}"
    return True, ratio, "ok"


def check_tibetan_gate(text: str, min_ratio: float = 0.55, min_chars: int = 2) -> Tuple[bool, str]:
    """Verify decoded Tibetan Unicode text contains valid U+0F00..U+0FFF script."""
    clean = (text or "").strip()
    if not clean:
        return False, "empty_transcript"
    chars = [c for c in clean if not c.isspace() and not c.isdigit()]
    if not chars:
        return False, "no_letters"
    matched = sum(1 for c in chars if 0x0F00 <= ord(c) <= 0x0FFF)
    latin_cnt = sum(1 for c in chars if "a" <= c.lower() <= "z")
    if matched < min_chars:
        return False, f"too_few_tibetan:{matched}"
    if latin_cnt > matched:
        return False, "latin_hallucination"
    if matched / float(len(chars)) < min_ratio:
        return False, "low_tibetan_ratio"
    return True, "ok"


class VoxLinguaBorderRouter:
    """
    Air-gapped spoken language ID gate strictly scoped to India-China border (LAC) speech:
      - Passes Chinese / dialects ('zh', 'yue') -> Primary Chinese ASR
      - Passes Tibetan ('bo') when enable_tibetan=True -> Tibetan CT2 INT8 Whisper
      - Rejects Nepali, Assamese, Burmese, Hindi, English, Japanese, etc.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_LID_MODEL,
        lang_map_path: str | Path = DEFAULT_LID_MAP,
        enable_tibetan: bool = True,
        providers: Optional[list[str]] = None,
        num_threads: int = 2,
    ):
        self.model_path = Path(model_path)
        self.lang_map_path = Path(lang_map_path)
        self.enable_tibetan = enable_tibetan

        if not self.model_path.exists() or not self.lang_map_path.exists():
            raise FileNotFoundError(
                f"Offline VoxLingua107 files not found: {self.model_path}, {self.lang_map_path}"
            )

        import onnxruntime as ort

        lmap = json.loads(self.lang_map_path.read_text(encoding="utf-8"))
        self.id_to_iso = [lmap[str(i)]["iso"] for i in range(len(lmap))]

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        eps = providers or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=eps)

    def predict(self, audio_16k: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        logits = self.session.run(["logits"], {"audio": audio_16k[None, :].astype(np.float32)})[0][0]
        ex = np.exp(logits - np.max(logits))
        probs = ex / np.sum(ex)
        top_idx = int(np.argmax(probs))
        prob_map = {self.id_to_iso[i]: float(probs[i]) for i in range(len(self.id_to_iso))}
        return self.id_to_iso[top_idx], float(probs[top_idx]), prob_map

    def route(self, audio_16k: np.ndarray) -> Tuple[str, str, float, str]:
        """
        Return (route_target, iso, confidence, reason):
          route_target in {'chinese', 'tibetan', 'reject'}
        """
        iso, prob, prob_map = self.predict(audio_16k)

        if self.enable_tibetan and iso in ALLOWED_TIBETAN_ISOS and prob >= 0.52:
            return "tibetan", "bo", prob, "ok"

        zh_score = max(prob_map.get("zh", 0.0), prob_map.get("yue", 0.0))
        if iso in ALLOWED_CHINESE_ISOS:
            return "chinese", iso, prob, "ok"

        # Block Nepali, Assamese, Burmese, Hindi, English, Japanese, Russian, European, etc.
        if iso in BLOCKED_NON_TARGET_ISOS and prob >= 0.52 and zh_score < 0.25:
            return "reject", iso, prob, f"blocked_non_target_lang:{iso}"

        # If uncertain and neither blocked clearly nor Tibetan, only let Chinese ASR verify if zh_score meaningful
        if zh_score >= 0.15 or prob < 0.52:
            return "chinese", iso, max(prob, zh_score), "uncertain_verify_chinese"

        return "reject", iso, prob, f"non_border_lang:{iso}"
