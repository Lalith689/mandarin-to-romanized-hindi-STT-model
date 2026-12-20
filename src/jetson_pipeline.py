"""
Single-Mic Air-Gapped Jetson Orin Nano Super Pipeline (India-China Border + Tibetan).

Stages:
  1. Single-mic 16 kHz mono -> highpass_120hz + DPDFNet4/GTCRN denoiser + acoustic gate
  2. VoxLingua107 strict border router:
       - Drops Nepali, Assamese, Burmese, Hindi, English, Japanese, Russian, European, noise
       - Routes Tibetan ('bo', toggleable) -> CTranslate2 INT8 op-whisper_small-ft-v2
       - Routes Chinese / dialects ('zh', 'yue') -> Branch primary Chinese ASR
  3. Script / anti-hallucination gate + DialectNormalizer (Sichuan/Shaanxi/Gansu/Yunnan/PLA terms)
  4. Offline Hy-MT3-1.8B-Q4_K_M (GGUF CUDA) w/ Tactical Glossary + RAM-only Context -> Devanagari Hindi
  5. Ohala schwa-deletion + tactical Hinglish -> LCD / console / optional HMAC-authenticated UDP
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.security_offline import (
    EphemeralMemoryBuffer,
    SecureFrameAuth,
    enforce_offline_env,
)

# Enforce strict offline mode before importing transformers / sherpa / llama_cpp
enforce_offline_env()

from src.asr_chinese_border import ChineseBorderASR  # noqa: E402
from src.border_gates import (  # noqa: E402
    VoxLinguaBorderRouter,
    check_zh_gate,
    highpass_120hz,
    passes_acoustic_gate,
)
from src.denoiser import DEFAULT_DENOISER_MODEL, load_offline_denoiser  # noqa: E402
from src.dialect_normalizer import DialectNormalizer  # noqa: E402
from src.hinglish_post import to_tactical_hinglish  # noqa: E402
from src.hymt3_translator import DEFAULT_HYMT3_GGUF, HyMT3Translator  # noqa: E402
from src.tibetan_asr import DEFAULT_TIBETAN_CT2_DIR, TibetanWhisperCT2  # noqa: E402


@dataclass
class PipelineConfig:
    asr_model_dir: Optional[str] = None
    lid_model_path: str = "models/lid/voxlingua107.onnx"
    lid_map_path: str = "models/lid/lang_map.json"
    tibetan_model_dir: str = str(DEFAULT_TIBETAN_CT2_DIR)
    mt_gguf_path: str = str(DEFAULT_HYMT3_GGUF)
    denoiser_model_path: str = DEFAULT_DENOISER_MODEL
    enable_denoiser: bool = True
    enable_tibetan: bool = True
    provider: str = "auto"  # 'auto' | 'cuda' | 'cpu'
    num_threads: int = 4
    max_latency_s: float = 5.0


@dataclass
class BorderPipelineResult:
    accepted: bool
    route: str
    iso: str
    confidence: float
    raw_transcript: str = ""
    normalized_text: str = ""
    dialect_summary: str = ""
    hindi_deva: str = ""
    hinglish: str = ""
    reason: str = ""
    timings_ms: Dict[str, float] = field(default_factory=dict)
    total_ms: float = 0.0
    within_budget: bool = True


def _resolve_provider(provider: str) -> str:
    if provider != "auto":
        return provider
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            return "cuda"
    except Exception:
        pass
    return "cpu"


class JetsonBorderTranslatorPipeline:
    """1-mic air-gapped India-China border translator designed for Jetson Orin Nano Super 8 GB."""

    def __init__(self, cfg: Optional[PipelineConfig] = None):
        self.cfg = cfg or PipelineConfig()
        resolved_provider = _resolve_provider(self.cfg.provider)
        ort_eps = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if resolved_provider == "cuda"
            else ["CPUExecutionProvider"]
        )

        self.denoiser = (
            load_offline_denoiser(self.cfg.denoiser_model_path, enabled=True, num_threads=2)
            if self.cfg.enable_denoiser and Path(self.cfg.denoiser_model_path).exists()
            else None
        )
        self.lid = VoxLinguaBorderRouter(
            model_path=self.cfg.lid_model_path,
            lang_map_path=self.cfg.lid_map_path,
            enable_tibetan=self.cfg.enable_tibetan,
            providers=ort_eps,
            num_threads=2,
        )
        self.zh_asr = ChineseBorderASR(
            model_dir=self.cfg.asr_model_dir,
            provider=resolved_provider,
            num_threads=self.cfg.num_threads,
        )
        self.tibetan_asr = (
            TibetanWhisperCT2(
                model_dir=self.cfg.tibetan_model_dir,
                device=resolved_provider,
            )
            if self.cfg.enable_tibetan and (Path(self.cfg.tibetan_model_dir) / "model.bin").exists()
            else None
        )
        self.normalizer = DialectNormalizer()
        self.translator = HyMT3Translator(
            model_path=self.cfg.mt_gguf_path,
            n_gpu_layers=-1 if resolved_provider == "cuda" else 0,
            n_threads=self.cfg.num_threads,
        )
        self.memory = EphemeralMemoryBuffer(max_turns=4)

    def process_utterance(self, audio_16k: np.ndarray, sr: int = 16000) -> BorderPipelineResult:
        """Process one VAD-segmented 16 kHz mono utterance under the <= 5 s budget."""
        t_start = time.perf_counter()
        timings: Dict[str, float] = {}

        # 1. Acoustic HPF & Denoising
        t0 = time.perf_counter()
        clean = highpass_120hz(np.asarray(audio_16k, dtype=np.float32), sr=sr)
        if self.denoiser is not None:
            clean = self.denoiser(clean, sr)
        ok_ac, ac_reason = passes_acoustic_gate(clean, sr=sr)
        timings["dsp_ms"] = (time.perf_counter() - t0) * 1000.0
        if not ok_ac:
            total = (time.perf_counter() - t_start) * 1000.0
            return BorderPipelineResult(
                False, "reject", "noise", 0.0, reason=ac_reason, timings_ms=timings, total_ms=total
            )

        # 2. Strict India-China Border LID Gate
        t0 = time.perf_counter()
        route, iso, conf, lid_reason = self.lid.route(clean)
        timings["lid_ms"] = (time.perf_counter() - t0) * 1000.0
        if route == "reject":
            total = (time.perf_counter() - t_start) * 1000.0
            return BorderPipelineResult(
                False, "reject", iso, conf, reason=lid_reason, timings_ms=timings, total_ms=total
            )

        # 3. Specialized Branch ASR
        t0 = time.perf_counter()
        if route == "tibetan":
            if self.tibetan_asr is None:
                total = (time.perf_counter() - t_start) * 1000.0
                return BorderPipelineResult(
                    False, "tibetan", "bo", conf, reason="tibetan_model_not_loaded",
                    timings_ms=timings, total_ms=total,
                )
            bo_res = self.tibetan_asr.transcribe(clean)
            timings["asr_ms"] = (time.perf_counter() - t0) * 1000.0
            if not bo_res.accepted:
                total = (time.perf_counter() - t_start) * 1000.0
                return BorderPipelineResult(
                    False, "tibetan", "bo", conf, raw_transcript=bo_res.text,
                    reason=bo_res.reason, timings_ms=timings, total_ms=total,
                )
            raw_text, norm_text, dialect_tag, mt_src_lang = (
                bo_res.text, bo_res.text, "Tibetan (bo)", "Tibetan"
            )
        else:
            zh_res = self.zh_asr.transcribe(clean, sr=sr)
            timings["asr_ms"] = (time.perf_counter() - t0) * 1000.0
            if not zh_res.accepted:
                total = (time.perf_counter() - t_start) * 1000.0
                return BorderPipelineResult(
                    False, "chinese", iso, conf, raw_transcript=zh_res.text,
                    reason=zh_res.reason, timings_ms=timings, total_ms=total,
                )
            ok_zh, _ratio, zh_reason = check_zh_gate(zh_res.text)
            if not ok_zh:
                total = (time.perf_counter() - t_start) * 1000.0
                return BorderPipelineResult(
                    False, "chinese", iso, conf, raw_transcript=zh_res.text,
                    reason=zh_reason, timings_ms=timings, total_ms=total,
                )
            norm_text, detected = self.normalizer.analyze_and_normalize(zh_res.text)
            dialect_tag = self.normalizer.get_dialect_summary(detected)
            raw_text = zh_res.text
            mt_src_lang = "Cantonese" if iso == "yue" else "Chinese"

        # 4. Offline Neural MT (Hy-MT3-1.8B Q4_K_M + Tactical Glossary + RAM-only Context)
        t0 = time.perf_counter()
        mt_res = self.translator.translate(
            norm_text,
            src_lang_name=mt_src_lang,
            context=self.memory.format_context(),
        )
        timings["mt_ms"] = (time.perf_counter() - t0) * 1000.0

        # 5. Ohala Schwa-Deletion & Tactical Hinglish Post-Processing
        t0 = time.perf_counter()
        hinglish_out = to_tactical_hinglish(mt_res.hindi_deva, source_chinese=raw_text)
        timings["hinglish_ms"] = (time.perf_counter() - t0) * 1000.0

        self.memory.add(iso, norm_text, mt_res.hindi_deva, hinglish_out)
        total = (time.perf_counter() - t_start) * 1000.0
        return BorderPipelineResult(
            accepted=True,
            route=route,
            iso=iso,
            confidence=conf,
            raw_transcript=raw_text,
            normalized_text=norm_text,
            dialect_summary=dialect_tag,
            hindi_deva=mt_res.hindi_deva,
            hinglish=hinglish_out,
            reason="ok",
            timings_ms=timings,
            total_ms=total,
            within_budget=(total / 1000.0) <= self.cfg.max_latency_s,
        )


def run_usb_mic_live(cfg: PipelineConfig, hmac_udp_host: Optional[str] = None, udp_port: int = 5006) -> None:
    """Air-gapped live 1-mic loop reading local USB/I2S mic through Silero VAD -> pipeline."""
    import socket
    import sounddevice as sd
    from src.vad import DEFAULT_VAD_MODEL, SileroVAD

    vad = SileroVAD(model_path=DEFAULT_VAD_MODEL, enabled=True)
    pipe = JetsonBorderTranslatorPipeline(cfg)
    auth = SecureFrameAuth()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if hmac_udp_host else None

    block = 512
    print(f"[*] Air-gapped Jetson Border Pipeline LIVE ({pipe.zh_asr.backend_name}) | Max latency={cfg.max_latency_s}s")
    print("[*] RAM-only session logs | Outbound internet locked OFF | Ctrl+C to stop")

    def _on_audio(indata, frames, _time_info, status):
        if status:
            return
        vad.accept_waveform(indata[:, 0].astype(np.float32))

    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", blocksize=block, callback=_on_audio):
        try:
            while True:
                segments = vad.pop_segments()
                for seg in segments:
                    res = pipe.process_utterance(seg, sr=16000)
                    if res.accepted:
                        budget_flag = "OK" if res.within_budget else "OVER_5S"
                        print(
                            f"\n[{res.iso.upper()} | {res.dialect_summary} | {res.total_ms:.0f} ms ({budget_flag})]\n"
                            f"  SRC: {res.raw_transcript}\n"
                            f"  HI : {res.hindi_deva}\n"
                            f"  ROM: {res.hinglish}"
                        )
                        if sock and hmac_udp_host:
                            frame = auth.sign(res.hinglish.encode("utf-8"))
                            sock.sendto(frame, (hmac_udp_host, udp_port))
                    else:
                        print(f"[DROP:{res.iso}] {res.reason} ({res.total_ms:.0f} ms)")
        except KeyboardInterrupt:
            pipe.memory.clear()
            print("\n[*] Stopped & wiped RAM context buffer.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Air-gapped 1-Mic Jetson Border Translator")
    ap.add_argument("--provider", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--no-tibetan", action="store_true", help="Disable Tibetan (Chinese dialects only)")
    ap.add_argument("--no-denoiser", action="store_true")
    ap.add_argument("--udp-out", default=None, help="Optional wristband UDP host (signed if SNYPTR_PSK_HEX set)")
    ap.add_argument("--udp-port", type=int, default=5006)
    args = ap.parse_args()

    cfg = PipelineConfig(
        provider=args.provider,
        enable_tibetan=not args.no_tibetan,
        enable_denoiser=not args.no_denoiser,
    )
    run_usb_mic_live(cfg, hmac_udp_host=args.udp_out, udp_port=args.udp_port)


if __name__ == "__main__":
    main()
