"""
Laptop GPU Runner for ASLP-lab/CN-MultiDialect-ASR -> Offline Romanised Hindi HUD.

Uses:
  - Input:  Laptop Microphone (Realtek Mic Array / DirectSound or MME) or WAV files
  - ASR:    ASLP-lab/CN-MultiDialect-ASR (Qwen3-ASR-1.7B CPT+SFT+OPSD, bfloat16 on CUDA GPU)
  - Filter: Strict Chinese + 18-Dialect whitelist (ignores English/Hindi/other languages & noise)
  - NMT:    Offline NLLB-200 CTranslate2 INT8 + DialectNormalizer -> Devanagari + Romanised Hindi
  - Output: Laptop Screen (Tkinter Tactical HUD GUI by default, or Terminal Live/Benchmark HUD)

Run with `.venv-gpu\\Scripts\\python.exe`:
  .venv-gpu\\Scripts\\python.exe run_gpu_multidialect.py --benchmark
  .venv-gpu\\Scripts\\python.exe run_gpu_multidialect.py --live
  .venv-gpu\\Scripts\\python.exe run_gpu_multidialect.py --gui
"""

import argparse
import collections
import os
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import sounddevice as sd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.asr_cn_multidialect import CNMultiDialectASR
from src.audio_processor import AudioProcessor, StreamingAGC
from src.denoiser import DEFAULT_DENOISER_MODEL, OfflineDenoiser, load_stream_denoiser
from src.translator import MandarinToHindiTranslator


SAMPLE_RATE = 16000
CHUNK_SIZE = 512  # 32ms @ 16kHz (matches Silero VAD & DPDFNet4 frame expectations)


def discover_laptop_mics() -> Tuple[List[Tuple[int, str]], Optional[int]]:
    """
    Discovers working 16 kHz mono laptop input microphones, preferring DirectSound/MME
    Realtek Microphone Array over virtual/Bluetooth hands-free devices.
    """
    devs = sd.query_devices()
    apis = sd.query_hostapis()
    candidates: List[Tuple[int, str, int]] = []  # (idx, label, priority)

    for idx, d in enumerate(devs):
        if int(d.get("max_input_channels", 0)) <= 0:
            continue
        name = str(d.get("name", ""))
        api_name = str(apis[d["hostapi"]]["name"])
        low = name.lower()

        # Skip speaker loopback / Bluetooth HSP hands-free noise sinks by default
        if any(bad in low for bad in ("hands-free", "pc speaker", "stereo mix", "steelseries sonar - stream")):
            continue
        if api_name not in ("Windows DirectSound", "MME", "Windows WASAPI"):
            continue

        prio = 100
        if "microphone array" in low or "realtek" in low:
            prio = 10 if api_name == "Windows DirectSound" else (20 if api_name == "MME" else 30)
        elif "primary sound capture" in low or "sound mapper" in low:
            prio = 50
        elif "microphone" in low:
            prio = 40 if api_name == "Windows DirectSound" else 60

        candidates.append((idx, f"[{idx}] {name} ({api_name})", prio))

    candidates.sort(key=lambda x: (x[2], x[0]))
    devices = [(idx, label) for idx, label, _ in candidates]
    preferred = devices[0][0] if devices else None
    return devices, preferred


def open_mic_stream_with_fallback(
    preferred_idx: Optional[int], devices: List[Tuple[int, str]], callback
) -> Tuple[sd.InputStream, int, str]:
    """Opens a 16kHz mono sounddevice.InputStream, falling back across candidate laptop mics."""
    ordered_idxs: List[Tuple[int, str]] = []
    if preferred_idx is not None:
        match_lbl = next((lbl for i, lbl in devices if i == preferred_idx), f"[{preferred_idx}] Selected Mic")
        ordered_idxs.append((preferred_idx, match_lbl))
    for i, lbl in devices:
        if i != preferred_idx:
            ordered_idxs.append((i, lbl))
    if not ordered_idxs:
        ordered_idxs.append((None, "System Default Mic"))

    last_err = None
    for dev_idx, dev_lbl in ordered_idxs:
        try:
            stream = sd.InputStream(
                device=dev_idx,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=CHUNK_SIZE,
                callback=callback,
            )
            stream.start()
            return stream, dev_idx if dev_idx is not None else -1, dev_lbl
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not open any laptop microphone at 16 kHz mono: {last_err}")


class GpuDialectPipeline:
    """Self-contained GPU ASR + Strict Chinese Filter + Offline Dialect-to-Romanised Hindi pipeline."""

    def __init__(
        self,
        asr_model_dir: str = "models/cn-multidialect-asr",
        nmt_model_dir: str = "models/nllb-ct2-int8",
        dtype: str = "bfloat16",
        enable_denoiser: bool = True,
    ):
        self.asr = CNMultiDialectASR(model_path=asr_model_dir, device="cuda:0", dtype=dtype)
        self.translator = MandarinToHindiTranslator(model_dir=nmt_model_dir, device="cpu")
        self.offline_denoiser = (
            OfflineDenoiser(DEFAULT_DENOISER_MODEL) if enable_denoiser and os.path.exists(DEFAULT_DENOISER_MODEL) else None
        )

    def process_audio(
        self, audio_or_path, sample_rate: int = SAMPLE_RATE, apply_offline_denoise: bool = False, beam_size: int = 1
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()

        audio_input = audio_or_path
        if isinstance(audio_input, np.ndarray):
            arr_chk = np.asarray(audio_input, dtype=np.float32)
            rms = float(np.sqrt(np.mean(arr_chk ** 2))) if arr_chk.size else 0.0
            if rms < 0.0015:
                dur = round(len(arr_chk) / float(sample_rate), 2) if sample_rate else 0.0
                return {
                    "accepted": False,
                    "audio_duration_sec": dur,
                    "qwen_language": "None",
                    "source_chinese": "",
                    "normalized_chinese": "",
                    "detected_dialect": "Ignored Silence (low energy)",
                    "devanagari_hindi": "",
                    "romanised_hindi": "",
                    "dialect_elements": [],
                    "metrics": {
                        "asr_latency_ms": 0.0,
                        "translation_latency_ms": 0.0,
                        "total_latency_ms": 0.0,
                        "real_time_factor": 0.0,
                        **self.asr.get_vram_stats(),
                    },
                }

        if apply_offline_denoise and self.offline_denoiser is not None:
            if isinstance(audio_or_path, str):
                import soundfile as sf

                wav, sr = sf.read(audio_or_path, dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != SAMPLE_RATE:
                    import librosa

                    wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
                audio_input = self.offline_denoiser.process(wav, SAMPLE_RATE)
            else:
                audio_input = self.offline_denoiser.process(np.asarray(audio_or_path, dtype=np.float32), sample_rate)

        t_asr0 = time.perf_counter()
        asr_res = self.asr.transcribe(audio_input, sample_rate=sample_rate)
        asr_ms = (time.perf_counter() - t_asr0) * 1000.0

        text = asr_res["text"]
        lang = asr_res["lang"]
        dur_sec = asr_res["duration_sec"]

        if not asr_res["is_chinese"]:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            reason = f"Ignored Non-Chinese ({lang})" if lang else "Ignored Silence/Noise"
            if text and lang:
                reason = f"Ignored {lang}: {text[:40]}"
            return {
                "accepted": False,
                "audio_duration_sec": dur_sec,
                "qwen_language": lang or "None",
                "source_chinese": "",
                "normalized_chinese": "",
                "detected_dialect": reason,
                "devanagari_hindi": "",
                "romanised_hindi": "",
                "dialect_elements": [],
                "metrics": {
                    "asr_latency_ms": round(asr_ms, 1),
                    "translation_latency_ms": 0.0,
                    "total_latency_ms": round(total_ms, 1),
                    "real_time_factor": round((total_ms / 1000.0) / dur_sec, 3) if dur_sec > 0 else 0.0,
                    **self.asr.get_vram_stats(),
                },
            }

        t_nmt0 = time.perf_counter()
        trans = self.translator.translate(text, beam_size=beam_size)
        nmt_ms = (time.perf_counter() - t_nmt0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "accepted": True,
            "audio_duration_sec": dur_sec,
            "qwen_language": lang or "Chinese",
            "source_chinese": trans["source_chinese"],
            "normalized_chinese": trans["normalized_chinese"],
            "detected_dialect": trans["detected_dialect"],
            "devanagari_hindi": trans["devanagari_hindi"],
            "romanised_hindi": trans["romanised_hindi"],
            "dialect_elements": trans["dialect_elements"],
            "metrics": {
                "asr_latency_ms": round(asr_ms, 1),
                "translation_latency_ms": round(nmt_ms, 1),
                "total_latency_ms": round(total_ms, 1),
                "real_time_factor": round((total_ms / 1000.0) / dur_sec, 3) if dur_sec > 0 else 0.0,
                **self.asr.get_vram_stats(),
            },
        }


def run_benchmark(pipeline: GpuDialectPipeline, apply_denoise: bool = False) -> None:
    samples = [
        ("Southwestern / Sichuanese (Barbed Wire)", "test_samples/border_patrol_sichuan_01_farfield_2.5m.wav"),
        ("Central Plains / Henan (Sentry Check)", "test_samples/border_sentry_henan_02_farfield_2.5m.wav"),
        ("Tactical Drone Alert (LAC Crossing)", "test_samples/tactical_drone_alert_03_farfield_2.5m.wav"),
        ("Outpost Muster (Sentry Assembly)", "test_samples/outpost_muster_04_farfield_2.5m.wav"),
    ]

    print("\n" + "=" * 90)
    print(f"GPU BENCHMARK: ASLP-lab/CN-MultiDialect-ASR (8 GB VRAM, offline_denoise={apply_denoise})")
    print("=" * 90)

    # Warmup GPU decode kernels before steady-state benchmark timing
    warmup_wav = "test_samples/border_patrol_sichuan_01_clean.wav"
    if os.path.exists(warmup_wav):
        _ = pipeline.asr.transcribe(warmup_wav)
    else:
        _ = pipeline.asr.transcribe(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

    asr_times: List[float] = []
    nmt_times: List[float] = []
    total_times: List[float] = []

    for desc, path in samples:
        if not os.path.exists(path):
            print(f"[-] Sample missing: {path}")
            continue
        res = pipeline.process_audio(path, apply_offline_denoise=apply_denoise, beam_size=1)
        m = res["metrics"]
        asr_times.append(m["asr_latency_ms"])
        nmt_times.append(m["translation_latency_ms"])
        total_times.append(m["total_latency_ms"])

        print(f"\n[Scenario]:         {desc}")
        print(f"[Audio File]:       {os.path.basename(path)} ({res['audio_duration_sec']}s)")
        print(f"[Qwen Lang Tag]:    {res['qwen_language']} | Accepted={res['accepted']}")
        print(f"[ASR Chinese]:      {res['source_chinese']}")
        print(f"[Dialect Tag]:      {res['detected_dialect']}")
        print(f"[Devanagari Hindi]: {res['devanagari_hindi']}")
        print(f"[ROMANISED HINDI]:  >>> {res['romanised_hindi']} <<<")
        print(
            f"[Telemetry]:        ASR: {m['asr_latency_ms']}ms | NMT: {m['translation_latency_ms']}ms | "
            f"Total: {m['total_latency_ms']}ms | RTF: {m['real_time_factor']}x | "
            f"VRAM Peak: {m['max_allocated_mb']} MB / {m['total_mb']} MB"
        )
        print("-" * 90)

    # Non-Chinese pure-noise rejection check
    noise = (np.random.randn(SAMPLE_RATE) * 0.0005).astype(np.float32)
    noise_res = pipeline.process_audio(noise, apply_offline_denoise=False)
    print(
        f"\n[Filter Check - Low Noise]: Accepted={noise_res['accepted']} | "
        f"Status={noise_res['detected_dialect']} | ASR={noise_res['metrics']['asr_latency_ms']}ms"
    )

    if total_times:
        vram = pipeline.asr.get_vram_stats()
        print("\n" + "=" * 90)
        print(
            f"SUMMARY ({len(total_times)} clips): "
            f"Avg ASR={np.mean(asr_times):.1f}ms | Avg NMT={np.mean(nmt_times):.1f}ms | "
            f"Avg Total={np.mean(total_times):.1f}ms | "
            f"VRAM Alloc={vram['allocated_mb']} MB | VRAM Peak={vram['max_allocated_mb']} MB / {vram['total_mb']} MB"
        )
        print("=" * 90 + "\n")


def run_file(pipeline: GpuDialectPipeline, file_path: str, apply_denoise: bool = False) -> None:
    if not os.path.exists(file_path):
        print(f"[!] File not found: {file_path}")
        return
    res = pipeline.process_audio(file_path, apply_offline_denoise=apply_denoise, beam_size=1)
    m = res["metrics"]
    print("\n" + "=" * 75)
    print(f"File:              {file_path} ({res['audio_duration_sec']}s)")
    print(f"Qwen Language:     {res['qwen_language']} (Accepted={res['accepted']})")
    print(f"ASR Chinese:       {res['source_chinese']}")
    print(f"Detected Dialect:  {res['detected_dialect']}")
    print(f"Devanagari Hindi:  {res['devanagari_hindi']}")
    print(f"ROMANISED HINDI:   {res['romanised_hindi']}")
    print(
        f"Telemetry:         ASR={m['asr_latency_ms']}ms | NMT={m['translation_latency_ms']}ms | "
        f"Total={m['total_latency_ms']}ms | Peak VRAM={m['max_allocated_mb']} MB"
    )
    print("=" * 75 + "\n")


def run_live_terminal(pipeline: GpuDialectPipeline, mic_idx: Optional[int], enable_denoiser: bool = True) -> None:
    devices, preferred = discover_laptop_mics()
    chosen = preferred if mic_idx is None else mic_idx

    processor = AudioProcessor()
    vad = processor.vad
    stream_agc = StreamingAGC()
    stream_den = load_stream_denoiser(DEFAULT_DENOISER_MODEL, enabled=enable_denoiser)

    audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=200)
    pre_roll = collections.deque(maxlen=10)
    speech_buf: List[np.ndarray] = []
    is_active = False
    silence_cnt = 0
    min_samples = int(0.45 * SAMPLE_RATE)
    max_samples = int(5.5 * SAMPLE_RATE)

    def _cb(indata, frames, time_info, status):
        try:
            audio_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    # Warmup CUDA once before listening
    warmup_wav = "test_samples/border_patrol_sichuan_01_clean.wav"
    _ = pipeline.asr.transcribe(warmup_wav if os.path.exists(warmup_wav) else np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    stream, actual_idx, actual_lbl = open_mic_stream_with_fallback(chosen, devices, _cb)

    vram = pipeline.asr.get_vram_stats()
    print("\n" + "=" * 80)
    print("LIVE GPU MULTI-DIALECT TRANSLATOR -> LAPTOP SCREEN HUD")
    print(f"  Mic Input : {actual_lbl}")
    print(f"  ASR Model : ASLP-lab/CN-MultiDialect-ASR (CUDA bfloat16)")
    print(f"  VRAM Usage: {vram['allocated_mb']} MB allocated / {vram['total_mb']} MB total")
    print("  Filter    : Chinese + Dialects ONLY (English/Hindi/other speech ignored)")
    print("  Controls  : Speak Mandarin/Chinese dialect into your laptop mic. Ctrl+C to quit.")
    print("=" * 80 + "\n")

    def _emit(arr: np.ndarray) -> None:
        dur = len(arr) / float(SAMPLE_RATE)
        res = pipeline.process_audio(arr, sample_rate=SAMPLE_RATE, apply_offline_denoise=False, beam_size=1)
        m = res["metrics"]
        if res["accepted"]:
            print(f"\n[{dur:.1f}s | {res['qwen_language']} | {res['detected_dialect']}]")
            print(f"  CHINESE   : {res['source_chinese']}")
            print(f"  DEVANAGARI: {res['devanagari_hindi']}")
            print(f"  ROMANISED : >>> {res['romanised_hindi']} <<<")
            print(
                f"  LATENCY   : ASR {m['asr_latency_ms']}ms + NMT {m['translation_latency_ms']}ms "
                f"= {m['total_latency_ms']}ms | VRAM Peak {m['max_allocated_mb']} MB"
            )
        else:
            print(f"[Filtered ({dur:.1f}s)]: {res['detected_dialect']} ({m['asr_latency_ms']}ms)")

    try:
        while True:
            raw_blk = audio_q.get()
            raw_blk = raw_blk - float(np.mean(raw_blk))
            rms = float(np.sqrt(np.mean(raw_blk ** 2)))
            agc_blk = stream_agc.process(raw_blk)
            clean_blk = stream_den.process(agc_blk, SAMPLE_RATE) if stream_den is not None else agc_blk
            if len(clean_blk) == 0:
                continue

            vad.accept_waveform(clean_blk)
            has_voice = vad.is_speech_detected()

            if has_voice:
                if not is_active:
                    speech_buf.extend(list(pre_roll))
                    is_active = True
                speech_buf.append(clean_blk)
                silence_cnt = 0
                if sum(len(x) for x in speech_buf) >= max_samples:
                    _emit(np.concatenate(speech_buf))
                    speech_buf = list(speech_buf[-8:]) if len(speech_buf) >= 8 else []
            else:
                pre_roll.append(clean_blk)
                if is_active:
                    speech_buf.append(clean_blk)
                    silence_cnt += 1
                    if silence_cnt >= 14:  # ~450ms silence
                        if sum(len(x) for x in speech_buf) >= min_samples:
                            _emit(np.concatenate(speech_buf))
                        speech_buf = []
                        is_active = False
                        silence_cnt = 0
    except KeyboardInterrupt:
        print("\n[*] Stopped live laptop GPU listening.")
    finally:
        stream.stop()
        stream.close()


def run_gui(asr_model_dir: str, nmt_model_dir: str, dtype: str, enable_denoiser: bool, initial_mic: Optional[int]) -> None:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("CN-MultiDialect-ASR GPU HUD (RTX 4070 Laptop | Chinese -> Romanised Hindi)")
    root.geometry("980x680")
    root.configure(bg="#0b1017")

    devices, preferred = discover_laptop_mics()
    default_idx = preferred if initial_mic is None else initial_mic

    state = {
        "pipeline": None,
        "running": False,
        "ptt_recording": False,
        "stream": None,
        "denoiser_enabled": enable_denoiser,
        "history": [],
        "rms": 0.0,
        "vad_active": False,
    }
    ui_queue: "queue.Queue[Tuple[str, Any]]" = queue.Queue()
    audio_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=300)
    ptt_chunks: List[np.ndarray] = []

    # Top Header
    top = tk.Frame(root, bg="#121a24", padx=16, pady=12)
    top.pack(fill="x")

    tk.Label(
        top,
        text="CN-MULTIDIALECT GPU TRANSLATOR",
        font=("Consolas", 15, "bold"),
        fg="#38bdf8",
        bg="#121a24",
    ).pack(side="left")

    vram_var = tk.StringVar(value="Model: Loading CN-MultiDialect-ASR (bfloat16)...")
    tk.Label(top, textvariable=vram_var, font=("Consolas", 10), fg="#94a3b8", bg="#121a24").pack(side="right")

    # Controls Bar
    ctrl = tk.Frame(root, bg="#0f1722", padx=16, pady=10)
    ctrl.pack(fill="x")

    tk.Label(ctrl, text="Laptop Mic:", font=("Segoe UI", 10), fg="#cbd5e1", bg="#0f1722").pack(side="left")
    mic_labels = [lbl for _, lbl in devices] or ["Default System Mic"]
    mic_var = tk.StringVar()
    default_lbl = next((lbl for i, lbl in devices if i == default_idx), mic_labels[0])
    mic_var.set(default_lbl)
    mic_combo = ttk.Combobox(ctrl, textvariable=mic_var, values=mic_labels, width=48, state="readonly")
    mic_combo.pack(side="left", padx=(6, 12))

    btn_live = tk.Button(
        ctrl,
        text="Start Live Mic",
        font=("Segoe UI", 10, "bold"),
        bg="#16a34a",
        fg="white",
        relief="flat",
        padx=14,
        pady=4,
        state="disabled",
    )
    btn_live.pack(side="left", padx=4)

    btn_ptt = tk.Button(
        ctrl,
        text="Hold to Talk (PTT)",
        font=("Segoe UI", 10, "bold"),
        bg="#2563eb",
        fg="white",
        relief="flat",
        padx=14,
        pady=4,
        state="disabled",
    )
    btn_ptt.pack(side="left", padx=4)

    btn_clear = tk.Button(
        ctrl,
        text="Clear",
        font=("Segoe UI", 10),
        bg="#334155",
        fg="white",
        relief="flat",
        padx=10,
        pady=4,
    )
    btn_clear.pack(side="right")

    # VU Meter & Status
    status_bar = tk.Frame(root, bg="#0b1017", padx=16, pady=6)
    status_bar.pack(fill="x")
    status_var = tk.StringVar(value="Initializing CUDA model and audio denoiser...")
    tk.Label(status_bar, textvariable=status_var, font=("Consolas", 10), fg="#fbbf24", bg="#0b1017").pack(side="left")

    vu_canvas = tk.Canvas(status_bar, width=220, height=14, bg="#1e293b", highlightthickness=0)
    vu_canvas.pack(side="right")
    vu_rect = vu_canvas.create_rectangle(0, 0, 0, 14, fill="#22c55e", outline="")

    # Primary Spotlight Output Card
    hero = tk.Frame(root, bg="#111c2d", padx=20, pady=18, highlightbackground="#1e3a5f", highlightthickness=1)
    hero.pack(fill="x", padx=16, pady=(6, 10))

    tk.Label(hero, text="ROMANISED HINDI OUTPUT (LIVE SCREEN HUD)", font=("Consolas", 10, "bold"), fg="#38bdf8", bg="#111c2d").pack(anchor="w")
    roman_var = tk.StringVar(value="[Waiting for model load...]")
    tk.Label(
        hero,
        textvariable=roman_var,
        font=("Segoe UI", 22, "bold"),
        fg="#f8fafc",
        bg="#111c2d",
        wraplength=910,
        justify="left",
    ).pack(anchor="w", pady=(6, 8))

    deva_var = tk.StringVar(value="")
    tk.Label(hero, textvariable=deva_var, font=("Segoe UI", 13), fg="#cbd5e1", bg="#111c2d", wraplength=910, justify="left").pack(anchor="w")

    zh_var = tk.StringVar(value="")
    tk.Label(hero, textvariable=zh_var, font=("Microsoft YaHei UI", 12), fg="#93c5fd", bg="#111c2d", wraplength=910, justify="left").pack(anchor="w", pady=(4, 0))

    meta_var = tk.StringVar(value="Strict Filter: Mandarin + 18 Dialects + Cantonese | Non-Chinese ignored")
    tk.Label(hero, textvariable=meta_var, font=("Consolas", 9), fg="#94a3b8", bg="#111c2d").pack(anchor="w", pady=(8, 0))

    # Rolling Transcript Log
    log_frame = tk.Frame(root, bg="#0b1017", padx=16, pady=4)
    log_frame.pack(fill="both", expand=True, pady=(0, 12))
    tk.Label(log_frame, text="TRANSCRIPT HISTORY", font=("Consolas", 10, "bold"), fg="#64748b", bg="#0b1017").pack(anchor="w")

    log_box = tk.Text(
        log_frame,
        bg="#0f1722",
        fg="#e2e8f0",
        font=("Consolas", 10),
        relief="flat",
        wrap="word",
        state="disabled",
        padx=10,
        pady=8,
    )
    log_box.pack(fill="both", expand=True, pady=(4, 0))

    def _append_log(line: str) -> None:
        log_box.configure(state="normal")
        log_box.insert("1.0", line + "\n" + ("-" * 88) + "\n")
        log_box.configure(state="disabled")

    def _clear_ui() -> None:
        roman_var.set("[Cleared - ready for Chinese speech]")
        deva_var.set("")
        zh_var.set("")
        log_box.configure(state="normal")
        log_box.delete("1.0", "end")
        log_box.configure(state="disabled")

    btn_clear.configure(command=_clear_ui)

    def _selected_mic_idx() -> Optional[int]:
        sel = mic_var.get()
        for idx, lbl in devices:
            if lbl == sel:
                return idx
        return preferred

    def _audio_cb(indata, frames, time_info, status):
        mono = indata[:, 0].copy()
        state["rms"] = float(np.sqrt(np.mean((mono - np.mean(mono)) ** 2)))
        if state["ptt_recording"]:
            ptt_chunks.append(mono)
        elif state["running"]:
            try:
                audio_q.put_nowait(mono)
            except queue.Full:
                pass

    def _worker_load():
        try:
            pipe = GpuDialectPipeline(
                asr_model_dir=asr_model_dir,
                nmt_model_dir=nmt_model_dir,
                dtype=dtype,
                enable_denoiser=enable_denoiser,
            )
            warmup_wav = "test_samples/border_patrol_sichuan_01_clean.wav"
            _ = pipe.asr.transcribe(warmup_wav if os.path.exists(warmup_wav) else np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
            state["pipeline"] = pipe
            ui_queue.put(("ready", pipe.asr.get_vram_stats()))
        except Exception as exc:
            ui_queue.put(("error", str(exc)))

    def _run_inference(arr: np.ndarray):
        pipe: GpuDialectPipeline = state["pipeline"]
        if pipe is None:
            return
        ui_queue.put(("status", "Transcribing on RTX GPU + Translating..."))
        res = pipe.process_audio(arr, sample_rate=SAMPLE_RATE, apply_offline_denoise=False, beam_size=1)
        ui_queue.put(("result", res))

    def _live_vad_loop():
        proc = AudioProcessor()
        vad = proc.vad
        agc = StreamingAGC()
        den = load_stream_denoiser(DEFAULT_DENOISER_MODEL, enabled=enable_denoiser)
        pre_roll = collections.deque(maxlen=10)
        buf: List[np.ndarray] = []
        active = False
        sil = 0
        min_samp = int(0.45 * SAMPLE_RATE)
        max_samp = int(5.5 * SAMPLE_RATE)

        while state["running"]:
            try:
                raw = audio_q.get(timeout=0.1)
            except queue.Empty:
                continue
            raw = raw - float(np.mean(raw))
            rms = float(np.sqrt(np.mean(raw ** 2)))
            agc_blk = agc.process(raw)
            clean_blk = den.process(agc_blk, SAMPLE_RATE) if den is not None else agc_blk
            if len(clean_blk) == 0:
                continue
            vad.accept_waveform(clean_blk)
            has_voice = vad.is_speech_detected()
            state["vad_active"] = has_voice

            if has_voice:
                if not active:
                    buf.extend(list(pre_roll))
                    active = True
                buf.append(clean_blk)
                sil = 0
                if sum(len(x) for x in buf) >= max_samp:
                    _run_inference(np.concatenate(buf))
                    buf = list(buf[-8:]) if len(buf) >= 8 else []
            else:
                pre_roll.append(clean_blk)
                if active:
                    buf.append(clean_blk)
                    sil += 1
                    if sil >= 14:
                        if sum(len(x) for x in buf) >= min_samp:
                            _run_inference(np.concatenate(buf))
                        buf = []
                        active = False
                        sil = 0
        state["vad_active"] = False

    def _ensure_mic_open() -> bool:
        if state["stream"] is not None:
            return True
        try:
            stream, _, lbl = open_mic_stream_with_fallback(_selected_mic_idx(), devices, _audio_cb)
            state["stream"] = stream
            status_var.set(f"Mic Open: {lbl}")
            return True
        except Exception as exc:
            status_var.set(f"Mic Error: {exc}")
            return False

    def _close_mic():
        if state["stream"] is not None:
            try:
                state["stream"].stop()
                state["stream"].close()
            except Exception:
                pass
            state["stream"] = None

    def _toggle_live():
        if state["pipeline"] is None:
            return
        if not state["running"]:
            while not audio_q.empty():
                audio_q.get_nowait()
            if not _ensure_mic_open():
                return
            state["running"] = True
            btn_live.configure(text="Stop Live Mic", bg="#dc2626")
            status_var.set("LIVE LISTENING (Chinese + Dialects -> Romanised Hindi)...")
            threading.Thread(target=_live_vad_loop, daemon=True).start()
        else:
            state["running"] = False
            btn_live.configure(text="Start Live Mic", bg="#16a34a")
            _close_mic()
            status_var.set("Stopped.")

    def _ptt_press(_event=None):
        if state["pipeline"] is None or state["running"]:
            return
        ptt_chunks.clear()
        if not _ensure_mic_open():
            return
        state["ptt_recording"] = True
        btn_ptt.configure(text="Recording... Release to Translate", bg="#ea580c")
        status_var.set("Recording PTT speech...")

    def _ptt_release(_event=None):
        if not state["ptt_recording"]:
            return
        state["ptt_recording"] = False
        btn_ptt.configure(text="Hold to Talk (PTT)", bg="#2563eb")
        chunks = list(ptt_chunks)
        ptt_chunks.clear()
        if not state["running"]:
            _close_mic()
        if not chunks:
            status_var.set("No audio captured.")
            return
        raw = np.concatenate(chunks)
        if len(raw) < int(0.2 * SAMPLE_RATE):
            status_var.set("Recording too short (<0.2s).")
            return
        threading.Thread(target=_run_inference, args=(raw,), daemon=True).start()

    btn_live.configure(command=_toggle_live)
    btn_ptt.bind("<ButtonPress-1>", _ptt_press)
    btn_ptt.bind("<ButtonRelease-1>", _ptt_release)

    def _poll_ui():
        # Update VU bar
        level = min(1.0, state["rms"] * 12.0)
        vu_canvas.coords(vu_rect, 0, 0, int(220 * level), 14)
        vu_canvas.itemconfig(vu_rect, fill="#ef4444" if state["vad_active"] else "#22c55e")

        while not ui_queue.empty():
            kind, payload = ui_queue.get_nowait()
            if kind == "ready":
                v = payload
                vram_var.set(f"RTX CUDA bfloat16 | VRAM: {v['allocated_mb']} / {v['total_mb']} MB")
                roman_var.set("[READY — Click 'Start Live Mic' or hold PTT & speak Chinese]")
                status_var.set("Model loaded & warmed up on RTX GPU. Ready.")
                btn_live.configure(state="normal")
                btn_ptt.configure(state="normal")
            elif kind == "error":
                status_var.set(f"Load Error: {payload}")
                roman_var.set(f"Error: {payload}")
            elif kind == "status":
                status_var.set(payload)
            elif kind == "result":
                r = payload
                m = r["metrics"]
                vram_var.set(
                    f"RTX CUDA bfloat16 | VRAM: {m['allocated_mb']} (peak {m['max_allocated_mb']}) / {m['total_mb']} MB"
                )
                if r["accepted"]:
                    roman_var.set(r["romanised_hindi"])
                    deva_var.set(f"Devanagari: {r['devanagari_hindi']}")
                    zh_var.set(f"Chinese ({r['qwen_language']} | {r['detected_dialect']}): {r['source_chinese']}")
                    meta_var.set(
                        f"Duration: {r['audio_duration_sec']}s | ASR: {m['asr_latency_ms']}ms | "
                        f"NMT: {m['translation_latency_ms']}ms | Total: {m['total_latency_ms']}ms"
                    )
                    _append_log(
                        f"[{r['qwen_language']} | {r['detected_dialect']} | {m['total_latency_ms']}ms]\n"
                        f"  ZH : {r['source_chinese']}\n"
                        f"  HI : {r['romanised_hindi']}  ({r['devanagari_hindi']})"
                    )
                    status_var.set("LIVE LISTENING..." if state["running"] else "Ready.")
                else:
                    status_var.set(f"Filtered: {r['detected_dialect']} ({m['asr_latency_ms']}ms)")
                    meta_var.set(f"Filtered non-Chinese/noise in {m['asr_latency_ms']}ms")

        root.after(40, _poll_ui)

    threading.Thread(target=_worker_load, daemon=True).start()
    root.after(40, _poll_ui)

    def _on_close():
        state["running"] = False
        _close_mic()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Laptop GPU Test Runner for ASLP-lab/CN-MultiDialect-ASR")
    parser.add_argument("--gui", action="store_true", help="Launch live laptop screen Tkinter HUD (default if no mode set)")
    parser.add_argument("--live", action="store_true", help="Run continuous laptop mic capture in terminal HUD")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark the 4 border dialect samples on RTX GPU")
    parser.add_argument("--file", type=str, default=None, help="Transcribe and translate a single audio file")
    parser.add_argument("--list-mics", action="store_true", help="List detected laptop microphone indices and exit")
    parser.add_argument("--mic", type=int, default=None, help="Specific sounddevice input device index")
    parser.add_argument("--model-dir", type=str, default="models/cn-multidialect-asr", help="Local CN-MultiDialect-ASR path")
    parser.add_argument("--nmt-dir", type=str, default="models/nllb-ct2-int8", help="Local NLLB-200 CT2 INT8 path")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--no-denoise", action="store_true", help="Disable DPDFNet4 speech denoiser")
    parser.add_argument("--denoise-files", action="store_true", help="Apply offline DPDFNet4 denoiser in --benchmark/--file")

    args = parser.parse_args()

    if args.list_mics:
        devices, pref = discover_laptop_mics()
        print("Detected Laptop Input Devices:")
        for idx, lbl in devices:
            mark = " <-- default" if idx == pref else ""
            print(f"  {lbl}{mark}")
        return

    if args.benchmark or args.file or args.live:
        pipe = GpuDialectPipeline(
            asr_model_dir=args.model_dir,
            nmt_model_dir=args.nmt_dir,
            dtype=args.dtype,
            enable_denoiser=not args.no_denoise,
        )
        if args.benchmark:
            run_benchmark(pipe, apply_denoise=args.denoise_files)
        elif args.file:
            run_file(pipe, args.file, apply_denoise=args.denoise_files)
        else:
            run_live_terminal(pipe, mic_idx=args.mic, enable_denoiser=not args.no_denoise)
    else:
        run_gui(
            asr_model_dir=args.model_dir,
            nmt_model_dir=args.nmt_dir,
            dtype=args.dtype,
            enable_denoiser=not args.no_denoise,
            initial_mic=args.mic,
        )


if __name__ == "__main__":
    main()
