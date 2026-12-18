"""
Unified Tactical Mandarin Dialect -> Romanised Hindi Translator Runner:
- GUI Mode: Standalone hardware device simulator
- Live Mode: Continuous microphone listening with VAD
- Benchmark Mode: Tests 2.5m far-field border dialect audio samples
- File Mode: Translates any specific audio file
"""

import os
import sys
import argparse
import time
import numpy as np

# Force UTF-8 stdout/stderr for Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

# Ensure root path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.pipeline import DialectSpeechToRomanHindiPipeline
from src.display_serial import CharacterLCD16x2, CharacterLCD20x4


def run_benchmark(lcd=None):
    pipeline = DialectSpeechToRomanHindiPipeline()
    samples = [
        ("Southwestern / Sichuanese (Barbed Wire)", "test_samples/border_patrol_sichuan_01_farfield_2.5m.wav"),
        ("Central Plains / Shaanxi (Sentry Check)", "test_samples/border_sentry_henan_02_farfield_2.5m.wav"),
        ("Tactical Drone Alert (LAC Crossing)", "test_samples/tactical_drone_alert_03_farfield_2.5m.wav"),
        ("Outpost Muster (Sentry Assembly)", "test_samples/outpost_muster_04_farfield_2.5m.wav")
    ]

    print("\n" + "="*85)
    print("FAR-FIELD (2.5M) BORDER MANDARIN SPEECH BENCHMARK")
    print("="*85)

    for desc, path in samples:
        if not os.path.exists(path):
            print(f"[-] Sample missing: {path}")
            continue

        res = pipeline.process_audio(path, is_far_field=True)
        print(f"\n[Scenario]:           {desc}")
        print(f"[Audio File]:         {os.path.basename(path)} ({res['audio_duration_sec']}s)")
        print(f"[ASR Chinese]:        {res['source_chinese']}")
        print(f"[Detected Dialect]:   {res['detected_dialect']}")
        print(f"[Devanagari Hindi]:   {res['devanagari_hindi']}")
        print(f"[ROMANISED HINDI]:    >>> {res['romanised_hindi']} <<<")
        m = res['metrics']
        print(f"[Telemetry]:          ASR: {m['asr_latency_ms']}ms | NMT: {m['translation_latency_ms']}ms | Total: {m['total_latency_ms']}ms | RTF: {m['real_time_factor']}x")

        if lcd:
            lcd.display(res['romanised_hindi'], dialect_tag=res['detected_dialect'])

        print("-" * 85)


def run_file(file_path, lcd=None):
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return

    pipeline = DialectSpeechToRomanHindiPipeline()
    print(f"\n[*] Processing audio file: {file_path}")
    res = pipeline.process_audio(file_path, is_far_field=True)
    print("\n" + "="*70)
    print(f"ASR Chinese:       {res['source_chinese']}")
    print(f"Detected Dialect:  {res['detected_dialect']}")
    print(f"Devanagari Hindi:  {res['devanagari_hindi']}")
    print(f"ROMANISED HINDI:   {res['romanised_hindi']}")
    print(f"Latency:           {res['metrics']['total_latency_ms']}ms (RTF: {res['metrics']['real_time_factor']}x)")
    print("="*70)

    if lcd:
        lcd.display(res['romanised_hindi'], dialect_tag=res['detected_dialect'])


def run_live(lcd=None, wifi_ip=None, udp_port=5005, serial_port=None, mic_mode="sum", mic_spacing=4.0, enable_denoiser=True, sep_mode="auto"):
    import collections
    import sounddevice as sd
    from src.audio_processor import AudioProcessor, StreamingAGC
    from src.denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser
    from src.standalone_gui import get_available_input_devices

    pipeline = DialectSpeechToRomanHindiPipeline(
        enable_denoiser=enable_denoiser,
        sep_mode=sep_mode,
        enable_context_engine=False,
    )
    processor = AudioProcessor()
    stream_agc = StreamingAGC()
    stream_den = load_stream_denoiser(DEFAULT_DENOISER_MODEL, enabled=enable_denoiser)
    sample_rate = 16000
    chunk_size = 512

    udp_or_serial_mic = None
    if wifi_ip or serial_port:
        from src.esp32_mic import open_mic
        udp_or_serial_mic = open_mic(
            port=serial_port,
            wifi=wifi_ip,
            udp_port=udp_port,
            mic_mode=mic_mode,
            mic_spacing_cm=mic_spacing,
        )
        print(f"[*] Connecting to ESP32-S3 pod ({wifi_ip or serial_port})...")
        if not udp_or_serial_mic.wait_ready(timeout=5.0):
            raise SystemExit(
                f"[!] No response from ESP32-S3 ({wifi_ip or serial_port}). "
                "Make sure Wi-Fi is connected to 'Translator-Pod' (192.168.4.1)."
            )
        udp_or_serial_mic.reset_input_buffer()
        if lcd is None:
            lcd = CharacterLCD16x2(mock_mode=True, udp_mic=udp_or_serial_mic)
        else:
            lcd.attach_udp_mic(udp_or_serial_mic)
        lcd.display("READY - SPEAK", dialect_tag="ESP32")
        source_desc = f"ESP32-S3 {'Wi-Fi UDP ' + wifi_ip if wifi_ip else 'Serial ' + serial_port} (mode={mic_mode})"
    else:
        devices, preferred_idx = get_available_input_devices()
        device_name = sd.query_devices(preferred_idx)['name'] if preferred_idx is not None else "Default"
        source_desc = f"[{preferred_idx}] {device_name}"

    print("\n" + "="*70)
    print(f"[*] LIVE FAR-FIELD LISTENING ACTIVE")
    print(f"    Audio Source: {source_desc}")
    print("    Distance: 2-3 meters (AGC + DPDFNet4 + Silero VAD + MossFormer2)")
    print("    Press Ctrl+C to stop.")
    print("="*70 + "\n")

    vad = processor.vad
    agc_l = StreamingAGC()
    agc_r = StreamingAGC()
    speech_buffer = []
    raw_speech_buffer = []
    l_buffer = []
    r_buffer = []
    pre_roll = collections.deque(maxlen=10) # 320ms pre-roll to prevent first syllable clipping
    raw_pre_roll = collections.deque(maxlen=10)
    l_pre_roll = collections.deque(maxlen=10)
    r_pre_roll = collections.deque(maxlen=10)
    is_speech_active = False
    silence_chunk_count = 0
    min_speech_samples = int(0.6 * sample_rate)
    max_speech_samples = int(4.5 * sample_rate)

    def _emit_chunk(audio_arr, raw_arr=None, lb=None, rb=None):
        duration = len(audio_arr) / sample_rate
        extra = [np.concatenate(lb), np.concatenate(rb)] if (lb and rb and len(lb) == len(rb)) else None
        print(f"\n[+] Live Speech Detected ({duration:.1f}s{', 3-stream' if extra else ''}) - Translating...")
        res = pipeline.process_audio(
            audio_arr,
            is_far_field=True,
            already_denoised=True,
            raw_fallback=raw_arr,
            extra_channels=extra,
            beam_size=1,
        )
        if res["source_chinese"]:
            print(f"    [Chinese ({res['detected_dialect']})]: {res['source_chinese']}")
            print(f"    [Devanagari]: {res['devanagari_hindi']}")
            print(f"    >>> ROMANISED HINDI: {res['romanised_hindi']} <<<")
            print(f"    [Latency: {res['metrics']['total_latency_ms']}ms]\n")
            if lcd:
                lcd.display(res['romanised_hindi'], dialect_tag=res['detected_dialect'])
        else:
            print(f"    [{res['detected_dialect']}]")

    def _process_stream_chunk(chunk, stereo=None):
        nonlocal is_speech_active, silence_chunk_count, speech_buffer, raw_speech_buffer, l_buffer, r_buffer
        rms = float(np.sqrt(np.mean(chunk**2)))
        raw_blk = stream_agc.process(chunk)
        clean_blk = stream_den.process(raw_blk, 16000) if stream_den is not None else raw_blk
        if len(clean_blk) == 0:
            return
        blk_l = agc_l.process(stereo[:, 0] - np.mean(stereo[:, 0])) if stereo is not None else None
        blk_r = agc_r.process(stereo[:, 1] - np.mean(stereo[:, 1])) if stereo is not None else None
        vad.accept_waveform(clean_blk)
        has_voice = vad.is_speech_detected() or (rms > 0.0022)

        if has_voice:
            if not is_speech_active:
                speech_buffer.extend(list(pre_roll))
                raw_speech_buffer.extend(list(raw_pre_roll))
                if l_pre_roll and r_pre_roll:
                    l_buffer.extend(list(l_pre_roll))
                    r_buffer.extend(list(r_pre_roll))
                is_speech_active = True
            speech_buffer.append(clean_blk)
            raw_speech_buffer.append(raw_blk)
            if blk_l is not None and blk_r is not None:
                l_buffer.append(blk_l)
                r_buffer.append(blk_r)
            silence_chunk_count = 0
            if sum(len(c) for c in speech_buffer) >= max_speech_samples:
                _emit_chunk(np.concatenate(speech_buffer), np.concatenate(raw_speech_buffer), l_buffer, r_buffer)
                speech_buffer = list(speech_buffer[-10:]) if len(speech_buffer) >= 10 else []
                raw_speech_buffer = list(raw_speech_buffer[-10:]) if len(raw_speech_buffer) >= 10 else []
                l_buffer = list(l_buffer[-10:]) if len(l_buffer) >= 10 else []
                r_buffer = list(r_buffer[-10:]) if len(r_buffer) >= 10 else []
        else:
            pre_roll.append(clean_blk)
            raw_pre_roll.append(raw_blk)
            if blk_l is not None and blk_r is not None:
                l_pre_roll.append(blk_l)
                r_pre_roll.append(blk_r)
            if is_speech_active:
                speech_buffer.append(clean_blk)
                raw_speech_buffer.append(raw_blk)
                if blk_l is not None and blk_r is not None:
                    l_buffer.append(blk_l)
                    r_buffer.append(blk_r)
                silence_chunk_count += 1
                if silence_chunk_count >= 14:
                    if sum(len(c) for c in speech_buffer) >= min_speech_samples:
                        _emit_chunk(np.concatenate(speech_buffer), np.concatenate(raw_speech_buffer), l_buffer, r_buffer)
                    speech_buffer = []
                    raw_speech_buffer = []
                    l_buffer = []
                    r_buffer = []
                    is_speech_active = False
                    silence_chunk_count = 0

    try:
        if udp_or_serial_mic is not None:
            while True:
                if hasattr(udp_or_serial_mic, "read_block_with_stereo"):
                    chunk, stereo = udp_or_serial_mic.read_block_with_stereo()
                else:
                    chunk, stereo = udp_or_serial_mic.read_block(), None
                if chunk is not None:
                    _process_stream_chunk(chunk - np.mean(chunk), stereo=stereo)
        else:
            with sd.InputStream(device=preferred_idx, samplerate=sample_rate, channels=1, dtype='float32', blocksize=chunk_size) as stream:
                while True:
                    data, _ = stream.read(chunk_size)
                    _process_stream_chunk(data.flatten())

    except KeyboardInterrupt:
        print("\n[*] Stopping live capture.")


def main():
    parser = argparse.ArgumentParser(description="Mandarin Dialect to Romanised Hindi Translator")
    parser.add_argument("--gui", action="store_true", help="Launch Standalone Hardware Device Simulator GUI")
    parser.add_argument("--benchmark", action="store_true", help="Run 2.5m far-field dialect test suite")
    parser.add_argument("--file", type=str, help="Transcribe & translate a WAV audio file")
    parser.add_argument("--live", action="store_true", help="Continuous live microphone listening")
    parser.add_argument("--wifi", type=str, default=None, help="ESP32-S3 Wi-Fi UDP IP (e.g. 192.168.4.1)")
    parser.add_argument("--udp-port", type=int, default=5005, help="ESP32-S3 UDP port (default: 5005)")
    parser.add_argument("--port", type=str, default=None, help="ESP32-S3 USB audio serial port")
    parser.add_argument("--mic-mode", type=str, default="sum", choices=["sum", "cardioid", "nlms", "left", "right"], help="Dual-mic beamformer mode")
    parser.add_argument("--mic-spacing", type=float, default=4.0, help="Mic spacing in cm for cardioid mode")
    parser.add_argument("--no-denoise", action="store_true", help="Disable DPDFNet4 neural denoiser")
    parser.add_argument("--sep-mode", type=str, default="auto", choices=["auto", "always", "off"], help="MossFormer2 2-speaker separation mode")
    parser.add_argument("--lcd", action="store_true", help="Enable 16x2 Character LCD visual output / emulation")
    parser.add_argument("--lcd20x4", action="store_true", help="Use 20x4 LCD grid instead of 16x2")
    parser.add_argument("--com", type=str, default=None, help="COM / Serial port for physical I2C LCD (e.g. COM3 or /dev/ttyUSB0)")

    args = parser.parse_args()

    lcd = None
    if args.lcd or args.lcd20x4 or args.com:
        if args.lcd20x4:
            lcd = CharacterLCD20x4(port=args.com, mock_mode=(args.com is None))
        else:
            lcd = CharacterLCD16x2(port=args.com, mock_mode=(args.com is None))

    if args.benchmark:
        run_benchmark(lcd=lcd)
    elif args.file:
        run_file(args.file, lcd=lcd)
    elif args.live or args.wifi or args.port:
        run_live(
            lcd=lcd,
            wifi_ip=args.wifi,
            udp_port=args.udp_port,
            serial_port=args.port,
            mic_mode=args.mic_mode,
            mic_spacing=args.mic_spacing,
            enable_denoiser=not args.no_denoise,
            sep_mode=args.sep_mode,
        )
    else:
        # Default: Launch the Ultimate Tactical Device Simulator GUI
        from src.standalone_gui import StandaloneDeviceSimulator
        app = StandaloneDeviceSimulator()
        app.mainloop()


if __name__ == "__main__":
    main()
