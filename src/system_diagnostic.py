"""
Unified System Health & End-to-End Pipeline Diagnostic Suite:
Checks packages, model assets, Dual-Mic Beamformer, DPDFNet4 Denoiser, Silero VAD,
MossFormer2 2-Speaker Separator, SenseVoice ASR, Border Dialect Normalizer,
NLLB-200 INT8, Qwen2.5 Context Engine, 16x2 LCD formatting, and ESP32-S3 UDP Loopback.
"""

import importlib
import math
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

# Ensure repo root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from src.beamformer import DualMicBeamformer, VALID_MIC_MODES
from src.denoiser import DEFAULT_DENOISER_MODEL, StreamDenoiser
from src.display_serial import CharacterLCD16x2
from src.esp32_mic import WifiMic, STEREO_SAMPLES
from src.pipeline import DialectSpeechToRomanHindiPipeline, is_valid_chinese
from src.separator import DEFAULT_SEP_MODEL, SpeechSeparator
from src.vad import DEFAULT_VAD_MODEL, SileroVAD


def _section(title: str) -> None:
    print(f"\n=== {title} ===")


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def _read_wav(path: str):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        audio = audio.reshape(-1, ch).mean(axis=1)
    return audio, sr


def main() -> int:
    failures = []
    warnings = []

    _section("1. Environment & Packages")
    _, _, free_bytes = shutil.disk_usage(".")
    print(f"Python:      {sys.version.split()[0]} ({platform.machine()})")
    print(f"CPU threads: {os.cpu_count()}")
    print(f"Disk free:   {free_bytes / (1024 ** 3):.1f} GB")

    for pkg in ["numpy", "scipy", "sounddevice", "serial", "sherpa_onnx", "onnxruntime", "ctranslate2", "transformers", "torch"]:
        try:
            m = importlib.import_module(pkg)
            ver = getattr(m, "__version__", "installed")
            extra = f" | providers={m.get_available_providers()}" if pkg == "onnxruntime" else ""
            print(f"  [OK] {pkg}: {ver}{extra}")
        except Exception as exc:
            failures.append(f"{pkg} missing: {exc}")
            print(f"  [FAIL] {pkg}: {exc}")

    _section("2. Model Asset Audit")
    assets = [
        ("SenseVoice ONNX", "models/sensevoice/model.int8.onnx"),
        ("SenseVoice Tokens", "models/sensevoice/tokens.txt"),
        ("NLLB-200 CT2 INT8", "models/nllb-ct2-int8/model.bin"),
        ("Qwen2.5-0.5B", "models/qwen2.5-0.5b/model.safetensors"),
        ("Silero VAD", DEFAULT_VAD_MODEL),
        ("DPDFNet4 Denoiser", DEFAULT_DENOISER_MODEL),
        ("MossFormer2 Separator", DEFAULT_SEP_MODEL),
    ]
    for label, rel in assets:
        p = ROOT_DIR / rel
        if p.is_file():
            print(f"  [OK]   {label:<24} {p.stat().st_size / 1e6:7.2f} MB  ({rel})")
        else:
            failures.append(f"Missing model: {rel}")
            print(f"  [MISS] {label:<24} ({rel})")

    sample_wav = ROOT_DIR / "test_samples" / "border_patrol_sichuan_01_farfield_2.5m.wav"
    if not sample_wav.is_file():
        failures.append(f"Missing test WAV: {sample_wav}")
        return 1

    wav_audio, wav_sr = _read_wav(str(sample_wav))
    wav_dur = len(wav_audio) / float(wav_sr)
    rng = np.random.default_rng(42)

    _section("3. Dual-Mic Beamformer Self-Test")
    try:
        t = np.arange(16000, dtype=np.float64)
        wave_l = (0.25 * np.sin(2.0 * np.pi * 1000.0 * t / 16000.0)).astype(np.float32)
        for mode in VALID_MIC_MODES:
            bf = DualMicBeamformer(mode=mode, sr=16000, spacing_cm=4.0)
            y = bf.process(np.column_stack((wave_l, wave_l)))
            assert y.shape == (16000,) and np.all(np.isfinite(y))
        bf_inv = DualMicBeamformer(mode="sum", sr=16000)
        inv_stereo = np.column_stack((wave_l, -wave_l))
        y_inv = np.concatenate([bf_inv.process(inv_stereo[i:i + 256]) for i in range(0, len(wave_l), 256)])
        assert bf_inv.polarity_flipped and _rms(y_inv[3200:]) > 0.8 * _rms(wave_l[3200:])
        print("  [PASS] All 5 dual-mic modes + inverted-polarity recovery verified")
    except Exception as exc:
        failures.append(f"Beamformer error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("4. DPDFNet4 Speech Denoiser")
    try:
        den = StreamDenoiser(str(ROOT_DIR / DEFAULT_DENOISER_MODEL))
        white = rng.normal(0.0, 0.05, 32000).astype(np.float32)
        parts = [den.process(white[i:i + 512], 16000) for i in range(0, len(white), 512)]
        parts.append(den.flush())
        w_out = np.concatenate([p for p in parts if len(p) > 0])
        atten_db = 20.0 * math.log10(max(_rms(white), 1e-9) / max(_rms(w_out), 1e-9))
        print(f"  White-noise attenuation: {atten_db:.2f} dB")
        if atten_db < 15.0:
            failures.append(f"DPDFNet4 low attenuation ({atten_db:.1f} dB)")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"DPDFNet4 error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("5. Silero Neural VAD")
    try:
        vad = SileroVAD(str(ROOT_DIR / DEFAULT_VAD_MODEL))
        white = rng.normal(0.0, 0.05, 32000).astype(np.float32)
        noise_segs = []
        for i in range(0, len(white), 512):
            noise_segs.extend(vad.accept(white[i:i + 512]))
        noise_segs.extend(vad.flush())
        vad.reset()
        speech_segs = []
        for i in range(0, len(wav_audio), 512):
            speech_segs.extend(vad.accept(wav_audio[i:i + 512]))
        speech_segs.extend(vad.flush())
        print(f"  White-noise segments={len(noise_segs)} (expect 0) | Speech segments={len(speech_segs)} (expect >=1)")
        if len(noise_segs) != 0 or len(speech_segs) < 1:
            failures.append(f"Silero VAD check failed (noise={len(noise_segs)}, speech={len(speech_segs)})")
        else:
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"Silero VAD error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("6. MossFormer2 2-Speaker Separation")
    try:
        sep = SpeechSeparator(str(ROOT_DIR / DEFAULT_SEP_MODEL), device="auto")
        t_axis = np.arange(len(wav_audio), dtype=np.float32) / float(wav_sr)
        competing = (0.04 * np.sin(2.0 * np.pi * 220.0 * t_axis)).astype(np.float32)
        t0 = time.perf_counter()
        kept = sep.active_tracks(wav_audio + competing, wav_sr)
        sep_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  Provider={sep.provider} ({sep.device_tag}) | Active tracks={len(kept)} | Time={sep_ms:.0f}ms")
        if len(kept) < 1:
            failures.append("MossFormer2 returned 0 tracks")
        else:
            if sep.device_tag != "dml":
                warnings.append(f"MossFormer2 running on CPU ({sep.provider}); auto-mode triggers only on overlapped speech.")
            print("  [PASS]")
    except Exception as exc:
        failures.append(f"MossFormer2 error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("7. Full End-to-End Unified Pipeline + Dialect & Noise Gate")
    try:
        pipe = DialectSpeechToRomanHindiPipeline(
            asr_model_dir=str(ROOT_DIR / "models/sensevoice"),
            nllb_model_dir=str(ROOT_DIR / "models/nllb-ct2-int8"),
            qwen_model_dir=str(ROOT_DIR / "models/qwen2.5-0.5b"),
            vad_model_path=str(ROOT_DIR / "models/vad/silero_vad.onnx"),
            denoiser_model_path=str(ROOT_DIR / DEFAULT_DENOISER_MODEL),
            sep_model_path=str(ROOT_DIR / DEFAULT_SEP_MODEL),
            enable_context_engine=True,
        )

        # 7a. Noise rejection
        noise = rng.normal(0.0, 0.05, 32000).astype(np.float32)
        res_noise = pipe.process_audio(noise, is_far_field=True)
        assert res_noise["romanised_hindi"] == "", f"Noise leaked through: {res_noise}"
        print(f"  Noise Gate:   [PASS] -> {res_noise['detected_dialect']}")

        # 7b. Sichuan far-field border sample
        res_zh = pipe.process_audio(str(sample_wav), is_far_field=True)
        print(f"  Chinese ASR:  {res_zh['source_chinese']}")
        print(f"  Dialect Tag:  {res_zh['detected_dialect']}")
        print(f"  Hinglish Out: {res_zh['romanised_hindi']}")
        print(f"  Metrics:      {res_zh['metrics']}")
        assert is_valid_chinese(res_zh["source_chinese"]), "Invalid Chinese recognition"
        assert "KANTEDAR TAAR" in res_zh["romanised_hindi"], "Tactical lexicon missing"
        print("  [PASS]")

        # 7c. 16x2 LCD + UDP Loopback sanity check
        lcd = CharacterLCD16x2(mock_mode=True)
        lines = lcd.format_text(res_zh["romanised_hindi"])
        assert all(len(l) == 16 for l in lines), f"Bad 16x2 line length: {lines}"
        print(f"  16x2 Wrap:    [PASS] ({len(lines)} rows x 16 chars)")
    except Exception as exc:
        failures.append(f"Unified pipeline error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("8. ESP32-S3 Stereo UDP Loopback Test")
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.settimeout(0.2)
        received_t = []

        def _fake_esp32():
            client = None
            pkt_s2 = b"S2" + (0).to_bytes(2, "little") + np.zeros((STEREO_SAMPLES, 2), dtype="<i2").tobytes()
            t_end = time.time() + 1.5
            while time.time() < t_end:
                try:
                    data, addr = srv.recvfrom(1024)
                    if data[:1] == b"H":
                        client = addr
                        srv.sendto(pkt_s2, client)
                    elif data[:1] == b"T":
                        received_t.append(data[1:].decode("ascii", "replace"))
                        break
                except socket.timeout:
                    if client:
                        srv.sendto(pkt_s2, client)

        th = threading.Thread(target=_fake_esp32, daemon=True)
        th.start()
        wm = WifiMic("127.0.0.1", port=port, mic_mode="sum")
        assert wm.wait_ready(timeout=1.5), "UDP handshake failed"
        assert wm.channels == 2, f"Expected 2ch stereo S2, got {wm.channels}"
        wm.write("CHOWKI ALERT|LAC CLEAR\n")
        th.join(timeout=1.0)
        wm.sock.close()
        srv.close()
        assert received_t == ["CHOWKI ALERT|LAC CLEAR"], f"Bad LCD frame: {received_t}"
        print("  [PASS] Stereo S2 audio RX + 16x2 LCD 'T' frame TX verified")
    except Exception as exc:
        failures.append(f"UDP loopback error: {exc}")
        print(f"  [FAIL] {exc}")

    _section("FINAL HEALTH SUMMARY")
    print(f"  Failures: {len(failures)} | Warnings: {len(warnings)}")
    for w in warnings:
        print(f"  [WARN] {w}")
    for f in failures:
        print(f"  [FAIL] {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
