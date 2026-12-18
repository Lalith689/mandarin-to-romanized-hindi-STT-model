"""
Standalone Hardware Device Simulator (GUI) - Enhanced Version:
- Multi-device Microphone Selector (auto-detects real physical hardware mic over virtual loopbacks)
- Clear On-Device status indicator (clarifies local air-gapped AI readiness)
- Silence & low-input warning banners
- 2-3m Far-Field Gain Boost & Noise Floor Filtering
- Preset Border Dialect Audio Injection buttons
"""

import os
import sys
import threading
import time
import queue
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import sounddevice as sd
import scipy.io.wavfile as wavfile

# Add project root to sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import DialectSpeechToRomanHindiPipeline
from src.display_serial import CharacterLCD16x2
from src.esp32_mic import WifiMic


def get_available_input_devices():
    """
    Returns list of (device_index, display_name) for available recording mics.
    Prioritizes physical hardware mics (Realtek, USB Array) over virtual cables (SteelSeries, VB-Cable).
    """
    devices = []
    preferred_idx = None
    try:
        all_devs = sd.query_devices()
        for idx, dev in enumerate(all_devs):
            if dev['max_input_channels'] > 0:
                name = dev['name']
                # Skip virtual audio devices if possible
                is_virtual = any(v in name.lower() for v in ['sonar', 'virtual', 'stereo mix', 'mapper'])
                devices.append((idx, name, is_virtual))

        # Pass 1: Prioritize physical laptop microphone array or Realtek
        for idx, name, is_virtual in devices:
            if not is_virtual and ('realtek' in name.lower() or 'array' in name.lower()):
                preferred_idx = idx
                break

        # Pass 2: Fallback to any physical mic
        if preferred_idx is None:
            for idx, name, is_virtual in devices:
                if not is_virtual and 'microphone' in name.lower():
                    preferred_idx = idx
                    break

        if preferred_idx is None and devices:
            preferred_idx = devices[0][0]
    except Exception as e:
        print("Error querying devices:", e)
        preferred_idx = None

    return devices, preferred_idx


class StandaloneDeviceSimulator(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("TACTICAL CHINESE DIALECT -> ROMANISED HINDI DEVICE SIMULATOR")
        self.geometry("960x780")
        self.configure(bg="#0B0E14")

        # Core state
        self.pipeline = None
        self.is_recording = False
        self.is_streaming = False
        self.is_listening_first = False
        self.listen_first_chunks = []
        self.audio_queue = queue.Queue()
        self.sample_rate = 16000
        self.recorded_chunks = []
        self.live_trans_feed = []
        self.live_chinese_feed = []

        # Device & Wi-Fi Pod selection
        self.available_devices, self.active_device_idx = get_available_input_devices()
        self.wifi_ip = self._detect_esp32_pod_ip()
        self.active_wifi_mic = None
        self.lcd_16x2 = None

        # Setup GUI Components
        self._create_header()
        self._create_device_chassis()
        self._create_controls()
        self._create_status_bar()

        # Start background model loader
        threading.Thread(target=self._load_pipeline_async, daemon=True).start()

        # Periodic GUI update
        self._update_vu_meter_loop()

    def _create_header(self):
        header_frame = tk.Frame(self, bg="#161B22", pady=8, padx=15)
        header_frame.pack(fill=tk.X)

        title_lbl = tk.Label(
            header_frame,
            text="[TACTICAL FIELD TRANSLATOR - STANDALONE UNIT SIMULATOR]",
            font=("Consolas", 12, "bold"),
            fg="#00FF66",
            bg="#161B22"
        )
        title_lbl.pack(side=tk.LEFT)

        self.model_status_lbl = tk.Label(
            header_frame,
            text="[INITIALIZING LOCAL AI...]",
            font=("Consolas", 10, "bold"),
            fg="#FFCC00",
            bg="#161B22"
        )
        self.model_status_lbl.pack(side=tk.RIGHT)

    def _create_device_chassis(self):
        """
        Simulates the physical ruggedized handheld hardware device frame & LCD screen.
        """
        chassis_outer = tk.Frame(self, bg="#21262D", padx=14, pady=12, bd=3, relief=tk.RIDGE)
        chassis_outer.pack(pady=10, padx=20, fill=tk.BOTH, expand=True)

        # Screen Bezel
        screen_frame = tk.Frame(chassis_outer, bg="#0D1117", bd=2, relief=tk.SUNKEN)
        screen_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 1. Screen Top Bar (Simulating Device Status HUD)
        hud_bar = tk.Frame(screen_frame, bg="#1F242C", height=28, padx=10)
        hud_bar.pack(fill=tk.X)

        tk.Label(hud_bar, text="[MIC: 2.5m FAR-FIELD AGC]", font=("Consolas", 9, "bold"), fg="#58A6FF", bg="#1F242C").pack(side=tk.LEFT)
        self.hud_dialect_lbl = tk.Label(hud_bar, text="TOPOLECT: READY", font=("Consolas", 9, "bold"), fg="#FF7B72", bg="#1F242C")
        self.hud_dialect_lbl.pack(side=tk.LEFT, padx=15)
        
        # State label: Clearly state LOCAL AI ACTIVE (AIR-GAPPED)
        self.hud_power_lbl = tk.Label(hud_bar, text="BATTERY: 98% | LOCAL AI: ACTIVE", font=("Consolas", 9, "bold"), fg="#7EE787", bg="#1F242C")
        self.hud_power_lbl.pack(side=tk.RIGHT)

        # 2. Chinese Dialect & ASR Stream Display
        asr_box = tk.LabelFrame(screen_frame, text=" INBOUND AUDIO & MANDARIN TRANSCRIPTION ", font=("Consolas", 9, "bold"), fg="#8B949E", bg="#0D1117", padx=10, pady=5)
        asr_box.pack(fill=tk.X, padx=10, pady=6)

        self.chinese_text_lbl = tk.Label(
            asr_box,
            text="[Standby - Click 'START LISTENING' or choose a dialect sample below]",
            font=("Microsoft YaHei UI", 12, "bold"),
            fg="#E6EDF3",
            bg="#0D1117",
            wraplength=850,
            justify=tk.LEFT,
            pady=4
        )
        self.chinese_text_lbl.pack(anchor=tk.W)

        self.dialect_info_lbl = tk.Label(
            asr_box,
            text="Dialect: Standby",
            font=("Consolas", 9),
            fg="#8B949E",
            bg="#0D1117"
        )
        self.dialect_info_lbl.pack(anchor=tk.W)

        # 3. Main Display: ROMANISED HINDI (HINGLISH) - Large High-Visibility Screen
        trans_box = tk.LabelFrame(screen_frame, text=" STANDALONE LCD DISPLAY: ROMANISED HINDI (HINGLISH) ", font=("Consolas", 10, "bold"), fg="#00FF66", bg="#05080C", padx=12, pady=8)
        trans_box.pack(fill=tk.BOTH, expand=True, padx=10, pady=6)

        self.roman_hindi_lbl = tk.Label(
            trans_box,
            text="WAITING FOR MANDARIN SPEECH INPUT...",
            font=("Consolas", 15, "bold"),
            fg="#39FF14", # Tactical High-Visibility Green
            bg="#05080C",
            wraplength=840,
            justify=tk.LEFT,
            pady=8
        )
        self.roman_hindi_lbl.pack(anchor=tk.W)

        self.devanagari_lbl = tk.Label(
            trans_box,
            text="Devanagari: प्रतीक्षा में...",
            font=("Nirmala UI", 11),
            fg="#79C0FF",
            bg="#05080C",
            wraplength=840,
            justify=tk.LEFT
        )
        self.devanagari_lbl.pack(anchor=tk.W, pady=3)

        # 4. Latency & Performance Telemetry
        self.telemetry_lbl = tk.Label(
            screen_frame,
            text="LATENCY: ASR: 0ms | NMT: 0ms | TOTAL: 0ms | RTF: 0.00x",
            font=("Consolas", 9),
            fg="#8B949E",
            bg="#0D1117",
            pady=4
        )
        self.telemetry_lbl.pack(fill=tk.X, padx=10)

    def _create_controls(self):
        ctrl_frame = tk.Frame(self, bg="#0B0E14", pady=5, padx=20)
        ctrl_frame.pack(fill=tk.X)

        # Row 1: Microphone selector & Dual-Mode Controls
        mic_frame = tk.LabelFrame(ctrl_frame, text=" 🎤 Dual Audio Capture & Translation Modes ", font=("Consolas", 9, "bold"), fg="#58A6FF", bg="#0B0E14", padx=10, pady=6)
        mic_frame.pack(fill=tk.X, pady=(0, 6))

        # Line 1: Hardware selector & VU meter
        line1 = tk.Frame(mic_frame, bg="#0B0E14")
        line1.pack(fill=tk.X, pady=(0, 6))

        tk.Label(line1, text="Audio Source:", font=("Consolas", 9), fg="#C9D1D9", bg="#0B0E14").pack(side=tk.LEFT, padx=(0, 5))

        # Device dropdown (includes ESP32-S3 Wi-Fi Pod + Local Microphones)
        dev_choices = [
            "[WIFI] ESP32-S3 Pod (192.168.4.1)",
            "[WIFI] Local Pod Simulator (127.0.0.1)",
        ] + [f"[{idx}] {name[:38]}" for idx, name, _ in self.available_devices]
        self.selected_dev_str = tk.StringVar()

        default_choice = ""
        if self.wifi_ip == "192.168.4.1":
            default_choice = "[WIFI] ESP32-S3 Pod (192.168.4.1)"
        else:
            for idx, name, _ in self.available_devices:
                if idx == self.active_device_idx:
                    default_choice = f"[{idx}] {name[:38]}"
                    break
        if not default_choice and dev_choices:
            default_choice = dev_choices[0]

        self.selected_dev_str.set(default_choice)

        self.dev_dropdown = ttk.Combobox(line1, textvariable=self.selected_dev_str, values=dev_choices, width=36, state="readonly")
        self.dev_dropdown.pack(side=tk.LEFT, padx=5)
        self.dev_dropdown.bind("<<ComboboxSelected>>", self._on_device_changed)

        tk.Label(line1, text="2-Mic:", font=("Consolas", 8), fg="#8B949E", bg="#0B0E14").pack(side=tk.LEFT, padx=(6, 2))
        self.mic_mode_var = tk.StringVar(value="sum")
        self.mic_mode_dropdown = ttk.Combobox(
            line1,
            textvariable=self.mic_mode_var,
            values=["sum", "cardioid", "nlms", "left", "right"],
            width=8,
            state="readonly",
        )
        self.mic_mode_dropdown.pack(side=tk.LEFT, padx=(0, 6))

        self.test_lcd_btn = tk.Button(
            line1,
            text="📟 TEST LCD",
            font=("Consolas", 8, "bold"),
            bg="#30363D",
            fg="#58A6FF",
            bd=0,
            padx=7,
            pady=2,
            command=self._test_esp32_lcd,
        )
        self.test_lcd_btn.pack(side=tk.LEFT, padx=(2, 6))

        tk.Label(line1, text="Signal:", font=("Consolas", 9), fg="#8B949E", bg="#0B0E14").pack(side=tk.LEFT, padx=(6, 4))
        self.vu_canvas = tk.Canvas(line1, width=120, height=18, bg="#161B22", highlightthickness=1, highlightbackground="#30363D")
        self.vu_canvas.pack(side=tk.LEFT, padx=5)
        self.vu_bar = self.vu_canvas.create_rectangle(0, 0, 0, 18, fill="#00FF66", width=0)

        # Line 2: The Two Translation Modes
        line2 = tk.Frame(mic_frame, bg="#0B0E14")
        line2.pack(fill=tk.X, pady=(2, 2))

        # MODE A: Live Streaming Mode
        self.stream_btn = tk.Button(
            line2,
            text="⚡ START LIVE STREAMING",
            font=("Consolas", 9, "bold"),
            bg="#238636",
            fg="white",
            activebackground="#2EA043",
            activeforeground="white",
            bd=0,
            padx=10,
            pady=4,
            command=self._toggle_streaming
        )
        self.stream_btn.pack(side=tk.LEFT, padx=(0, 6))

        tk.Label(line2, text="Window:", font=("Consolas", 8), fg="#8B949E", bg="#0B0E14").pack(side=tk.LEFT)
        self.chunk_size_var = tk.StringVar(value="5.0s (Balanced)")
        self.chunk_dropdown = ttk.Combobox(
            line2,
            textvariable=self.chunk_size_var,
            values=["3.0s (Fast HUD)", "5.0s (Balanced)", "7.5s (Full Sentences)"],
            width=18,
            state="readonly"
        )
        self.chunk_dropdown.pack(side=tk.LEFT, padx=(3, 15))

        tk.Label(line2, text="|", font=("Consolas", 10), fg="#30363D", bg="#0B0E14").pack(side=tk.LEFT, padx=5)

        # MODE B: Listen First, Then Translate (High Precision)
        self.listen_first_btn = tk.Button(
            line2,
            text="🎙️ LISTEN FIRST, THEN TRANSLATE",
            font=("Consolas", 9, "bold"),
            bg="#1F6FEB",
            fg="white",
            activebackground="#388BFD",
            activeforeground="white",
            bd=0,
            padx=10,
            pady=4,
            command=self._toggle_listen_first
        )
        self.listen_first_btn.pack(side=tk.LEFT, padx=(10, 12))

        # Reset Memory Button
        self.reset_btn = tk.Button(
            line2,
            text="🔄 RESET MEMORY",
            font=("Consolas", 8, "bold"),
            bg="#21262D",
            fg="#8B949E",
            activebackground="#30363D",
            activeforeground="#C9D1D9",
            bd=1,
            padx=8,
            pady=3,
            command=self._reset_memory
        )
        self.reset_btn.pack(side=tk.RIGHT, padx=5)

        # Row 2: Dialect Test Samples (One-click Far-Field tests)
        test_frame = tk.LabelFrame(ctrl_frame, text=" 🎯 Quick Test: Inject Border Dialect Audio Samples (2.5m Simulation) ", font=("Consolas", 9, "bold"), fg="#FF7B72", bg="#0B0E14", padx=10, pady=6)
        test_frame.pack(fill=tk.X)

        samples = [
            ("Sichuanese (Barbed Wire)", "test_samples/border_patrol_sichuan_01_farfield_2.5m.wav"),
            ("Shaanxi / Central Plains (Sentry)", "test_samples/border_sentry_henan_02_farfield_2.5m.wav"),
            ("Drone Alert (LAC Airspace)", "test_samples/tactical_drone_alert_03_farfield_2.5m.wav"),
            ("Outpost Muster (Sichuan)", "test_samples/outpost_muster_04_farfield_2.5m.wav")
        ]

        for label, filepath in samples:
            btn = tk.Button(
                test_frame,
                text=label,
                font=("Consolas", 9, "bold"),
                bg="#21262D",
                fg="#C9D1D9",
                activebackground="#30363D",
                activeforeground="white",
                bd=1,
                padx=8,
                pady=4,
                command=lambda p=filepath: self._process_sample_file(p)
            )
            btn.pack(side=tk.LEFT, padx=4, pady=2)

        # Row 3: Conversational Context Buffer (Qwen2.5)
        ctx_frame = tk.Frame(ctrl_frame, bg="#0B0E14", pady=2)
        ctx_frame.pack(fill=tk.X, pady=(4, 0))

        self.ctx_turns_lbl = tk.Label(ctx_frame, text="Context Memory: 0 dialogue turns stored", font=("Consolas", 9, "bold"), fg="#58A6FF", bg="#0B0E14")
        self.ctx_turns_lbl.pack(side=tk.LEFT, padx=(5, 10))

        self.reset_ctx_btn = tk.Button(
            ctx_frame,
            text="🔄 CLEAR CONVERSATION CONTEXT",
            font=("Consolas", 8, "bold"),
            bg="#30363D",
            fg="#F0F6FC",
            bd=0,
            padx=8,
            pady=2,
            command=self._clear_context_memory
        )
        self.reset_ctx_btn.pack(side=tk.LEFT, padx=5)

        self.use_denoiser_var = tk.BooleanVar(value=True)
        tk.Checkbutton(
            ctx_frame,
            text="DPDFNet4 Denoise (~0.7s)",
            variable=self.use_denoiser_var,
            command=self._sync_pipeline_flags,
            font=("Consolas", 8),
            fg="#79C0FF",
            bg="#0B0E14",
            selectcolor="#161B22",
            activebackground="#0B0E14",
            activeforeground="#79C0FF",
        ).pack(side=tk.RIGHT, padx=6)

        self.use_qwen_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            ctx_frame,
            text="Qwen2.5 Context (~1.1s)",
            variable=self.use_qwen_var,
            command=self._sync_pipeline_flags,
            font=("Consolas", 8),
            fg="#7EE787",
            bg="#0B0E14",
            selectcolor="#161B22",
            activebackground="#0B0E14",
            activeforeground="#7EE787",
        ).pack(side=tk.RIGHT, padx=6)

    def _sync_pipeline_flags(self):
        if self.pipeline:
            self.pipeline.use_denoiser = bool(self.use_denoiser_var.get())
            self.pipeline.use_context = bool(self.use_qwen_var.get())

    def _clear_context_memory(self):
        if self.pipeline:
            self.pipeline.reset_conversation_history()
            self.ctx_turns_lbl.config(text="Context Memory: 0 dialogue turns stored")
            messagebox.showinfo("Context Cleared", "Conversational context memory has been cleared for a fresh dialogue.")

    def _create_status_bar(self):
        status_frame = tk.Frame(self, bg="#161B22", pady=4, padx=15)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)

        self.footer_lbl = tk.Label(
            status_frame,
            text="Notice: 'Local AI: Active' means 100% on-device air-gapped operation (zero internet needed). Tested on Laptop | Target: Jetson / RK3588",
            font=("Consolas", 8),
            fg="#8B949E",
            bg="#161B22"
        )
        self.footer_lbl.pack(side=tk.LEFT)

    def _detect_esp32_pod_ip(self):
        """Auto-select ESP32-S3 Pod if Windows is already on the 192.168.4.x SoftAP subnet."""
        try:
            import socket
            hostname = socket.gethostname()
            for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
                if info[4][0].startswith("192.168.4."):
                    return "192.168.4.1"
        except Exception:
            pass
        return None

    def _push_to_16x2_lcd(self, text: str, dialect_tag: str = ""):
        """Sends text to connected WifiMic or directly to selected self.wifi_ip over UDP."""
        if self.lcd_16x2 is None:
            self.lcd_16x2 = CharacterLCD16x2(mock_mode=True, udp_mic=self.active_wifi_mic)
        if self.active_wifi_mic is not None:
            self.lcd_16x2.attach_udp_mic(self.active_wifi_mic)
            self.lcd_16x2.display(text, dialect_tag=dialect_tag)
        elif self.wifi_ip:
            import socket
            target = (self.wifi_ip, 5005)
            class _UdpWriter:
                def write(self, data):
                    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    try:
                        s.sendto(b"T" + data.rstrip(b"\r\n"), target)
                    finally:
                        s.close()
            self.lcd_16x2.attach_udp_mic(_UdpWriter())
            self.lcd_16x2.display(text, dialect_tag=dialect_tag)

    def _test_esp32_lcd(self):
        target_ip = self.wifi_ip or "192.168.4.1"
        import socket
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.sendto(b"T16X2 LCD READY!|WIFI LINK ACTIVE", (target_ip, 5005))
            self.hud_dialect_lbl.config(text=f"LCD PINGED -> {target_ip}")
        except Exception as e:
            messagebox.showerror("ESP32-S3 LCD Error", f"Failed to send UDP packet to {target_ip}:5005\n{e}")
        finally:
            sock.close()

    def _on_device_changed(self, event=None):
        choice = self.selected_dev_str.get()
        if choice.startswith("[WIFI]"):
            self.wifi_ip = "127.0.0.1" if "127.0.0.1" in choice else "192.168.4.1"
            print(f"[*] Switched audio source to ESP32-S3 Wi-Fi UDP: {self.wifi_ip}")
        elif choice and choice.startswith("["):
            try:
                self.wifi_ip = None
                idx = int(choice.split("]")[0].replace("[", ""))
                self.active_device_idx = idx
                print(f"[*] Switched recording microphone to: [{idx}]")
            except Exception as e:
                print("Error parsing device index:", e)

    def _load_pipeline_async(self):
        try:
            self.pipeline = DialectSpeechToRomanHindiPipeline(device="cpu", enable_context_engine=False)
            self._sync_pipeline_flags()
            self.model_status_lbl.config(text="[SYSTEM: FAST EDGE AI READY (<0.5s)]", fg="#00FF66")
        except Exception as e:
            self.model_status_lbl.config(text=f"[SYSTEM ERROR: {e}]", fg="#FF4444")

    def _process_sample_file(self, wav_path):
        if not self.pipeline:
            messagebox.showwarning("Models Initializing", "Offline AI models are loading into RAM. Please wait a moment.")
            return

        if not os.path.exists(wav_path):
            messagebox.showerror("File Not Found", f"Sample file not found: {wav_path}")
            return

        threading.Thread(target=self._run_inference_worker, args=(wav_path, True), daemon=True).start()

    def _reset_memory(self):
        if self.pipeline:
            self.pipeline.reset_conversation_history()
            self.live_trans_feed = []
            self.live_chinese_feed = []
            self.chinese_text_lbl.config(text="[Conversation memory cleared. Ready for fresh clean input.]")
            self.roman_hindi_lbl.config(text="READY (MEMORY RESET)")
            self.devanagari_lbl.config(text="Devanagari: Ready")

    def _toggle_streaming(self):
        if not self.pipeline:
            messagebox.showwarning("Models Initializing", "Offline AI models are loading into RAM. Please wait a moment.")
            return

        if not self.is_streaming:
            # Start streaming
            self.is_streaming = True
            self.stream_btn.config(text="🛑 STOP STREAMING", bg="#DA3633")
            self.listen_first_btn.config(state="disabled")
            self.chunk_dropdown.config(state="disabled")
            self.chinese_text_lbl.config(text="[Live Streaming Active: Speak in Mandarin/Dialects...]")
            self.roman_hindi_lbl.config(text="LISTENING CONTINUOUSLY...")
            threading.Thread(target=self._record_streaming_worker, daemon=True).start()
        else:
            # Stop streaming
            self.is_streaming = False
            self.stream_btn.config(text="⚡ START LIVE STREAMING", bg="#238636")
            self.listen_first_btn.config(state="normal")
            self.chunk_dropdown.config(state="readonly")
            self.chinese_text_lbl.config(text="[Live Streaming Paused]")

    def _iter_audio_blocks(self, flag_attr: str):
        """Yields (mono_512, stereo_512_or_None) from either ESP32-S3 Wi-Fi UDP or local mic."""
        chunk_len = 512
        if self.wifi_ip:
            mode = self.mic_mode_var.get()
            wmic = WifiMic(self.wifi_ip, mic_mode=mode)
            if not wmic.wait_ready(timeout=4.0):
                raise RuntimeError(
                    f"No UDP response from ESP32-S3 at {self.wifi_ip}:5005. "
                    "Connect Wi-Fi to 'Translator-Pod' (password: 12345678)."
                )
            wmic.reset_input_buffer()
            self.active_wifi_mic = wmic
            if self.lcd_16x2 is None:
                self.lcd_16x2 = CharacterLCD16x2(mock_mode=True, udp_mic=wmic)
            else:
                self.lcd_16x2.attach_udp_mic(wmic)
            self.lcd_16x2.display("READY - SPEAK", dialect_tag="ESP32")
            try:
                while getattr(self, flag_attr):
                    blk, stereo = wmic.read_block_with_stereo()
                    if blk is not None:
                        yield blk - np.mean(blk), stereo
            finally:
                try:
                    wmic.sock.close()
                except Exception:
                    pass
                self.active_wifi_mic = None
        else:
            device_id = self.active_device_idx
            with sd.InputStream(device=device_id, samplerate=self.sample_rate, channels=1, dtype='float32', blocksize=chunk_len) as stream:
                while getattr(self, flag_attr):
                    data, _ = stream.read(chunk_len)
                    yield data.flatten(), None

    def _record_streaming_worker(self):
        import collections
        from src.audio_processor import StreamingAGC
        from src.denoiser import DEFAULT_DENOISER_MODEL, load_stream_denoiser
        from src.vad import SileroVAD

        device_id = self.wifi_ip or self.active_device_idx
        stream_agc = StreamingAGC()
        agc_l = StreamingAGC()
        agc_r = StreamingAGC()
        stream_den = load_stream_denoiser(DEFAULT_DENOISER_MODEL, enabled=bool(self.use_denoiser_var.get()))
        stream_vad = SileroVAD(threshold=0.35, min_silence_duration=0.45, min_speech_duration=0.20, max_speech_duration=4.0)
        stream_vad.reset()

        win_str = self.chunk_size_var.get()
        if "3.0s" in win_str:
            max_seconds = 3.2
        elif "7.5s" in win_str:
            max_seconds = 7.5
        else:
            max_seconds = 4.5

        speech_buffer = []
        raw_speech_buffer = []
        l_buffer = []
        r_buffer = []
        pre_roll = collections.deque(maxlen=10)
        raw_pre_roll = collections.deque(maxlen=10)
        l_pre_roll = collections.deque(maxlen=10)
        r_pre_roll = collections.deque(maxlen=10)
        is_speech_active = False
        silence_chunk_count = 0
        min_speech_samples = int(0.6 * self.sample_rate)
        max_speech_samples = int(max_seconds * self.sample_rate)

        def _dispatch_chunk(s_buf, raw_buf, lb, rb):
            chunk_audio = np.concatenate(s_buf)
            raw_audio = np.concatenate(raw_buf)
            extra = None
            if lb and rb and len(lb) == len(s_buf):
                extra = [np.concatenate(lb), np.concatenate(rb)]
            threading.Thread(
                target=self._run_inference_worker,
                args=(chunk_audio, True, True, raw_audio, extra),
                daemon=True,
            ).start()

        try:
            for samples, stereo in self._iter_audio_blocks("is_streaming"):
                if len(samples) == 0:
                    continue
                rms = float(np.sqrt(np.mean(samples**2)))
                self.audio_queue.put(rms)

                raw_blk = stream_agc.process(samples)
                clean_blk = stream_den.process(raw_blk, 16000) if (stream_den is not None and self.use_denoiser_var.get()) else raw_blk
                if len(clean_blk) == 0:
                    continue

                blk_l = agc_l.process(stereo[:, 0] - np.mean(stereo[:, 0])) if stereo is not None else None
                blk_r = agc_r.process(stereo[:, 1] - np.mean(stereo[:, 1])) if stereo is not None else None

                stream_vad.accept(clean_blk)
                has_voice = stream_vad.is_speech or (rms > 0.0022)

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

                    current_len = sum(len(c) for c in speech_buffer)
                    if current_len >= max_speech_samples:
                        _dispatch_chunk(speech_buffer, raw_speech_buffer, l_buffer, r_buffer)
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
                                _dispatch_chunk(speech_buffer, raw_speech_buffer, l_buffer, r_buffer)
                            speech_buffer = []
                            raw_speech_buffer = []
                            l_buffer = []
                            r_buffer = []
                            is_speech_active = False
                            silence_chunk_count = 0

            if speech_buffer and is_speech_active and sum(len(c) for c in speech_buffer) >= min_speech_samples:
                _dispatch_chunk(speech_buffer, raw_speech_buffer, l_buffer, r_buffer)

        except Exception as e:
            print("Mic capture error in streaming:", e)
            self.is_streaming = False
            self.after(0, lambda: self.stream_btn.config(text="⚡ START LIVE STREAMING", bg="#238636"))
            self.after(0, lambda: self.listen_first_btn.config(state="normal"))
            self.after(0, lambda: self.chunk_dropdown.config(state="readonly"))
            self.after(0, lambda err=e: messagebox.showerror("Audio Source Error", f"Failed to capture from [{device_id}]: {err}"))

    def _toggle_listen_first(self):
        if not self.pipeline:
            messagebox.showwarning("Models Initializing", "Offline AI models are loading into RAM. Please wait a moment.")
            return

        if not self.is_listening_first:
            # Start recording full audio
            self.is_listening_first = True
            self.listen_first_chunks = []
            self.listen_first_btn.config(text="🛑 STOP & TRANSLATE", bg="#DA3633")
            self.stream_btn.config(state="disabled")
            self.chinese_text_lbl.config(text="[Recording full speech... Speak complete sentences, then click 'STOP & TRANSLATE']")
            self.roman_hindi_lbl.config(text="RECORDING FULL STATEMENT (HIGH PRECISION)...")
            threading.Thread(target=self._record_listen_first_worker, daemon=True).start()
        else:
            # Stop recording and translate whole audio
            self.is_listening_first = False
            self.listen_first_btn.config(text="🎙️ LISTEN FIRST, THEN TRANSLATE", bg="#1F6FEB")
            self.stream_btn.config(state="normal")

            if self.listen_first_chunks:
                full_audio = np.concatenate(self.listen_first_chunks)
                min_samples = int(0.5 * self.sample_rate)
                if len(full_audio) >= min_samples:
                    self.hud_power_lbl.config(text="AI: TRANSLATING COMPLETE AUDIO...", fg="#FFD700")
                    threading.Thread(target=self._run_inference_worker, args=(full_audio, True), daemon=True).start()
                else:
                    self.roman_hindi_lbl.config(text="AUDIO CLIP TOO SHORT (PLEASE SPEAK LONGER)")
            else:
                self.roman_hindi_lbl.config(text="NO AUDIO CAPTURED")

    def _record_listen_first_worker(self):
        device_id = self.wifi_ip or self.active_device_idx

        try:
            for samples, _ in self._iter_audio_blocks("is_listening_first"):
                rms = float(np.sqrt(np.mean(samples**2)))
                self.audio_queue.put(rms)
                self.listen_first_chunks.append(samples)
        except Exception as e:
            print("Mic capture error in listen-first:", e)
            self.is_listening_first = False
            self.after(0, lambda: self.listen_first_btn.config(text="🎙️ LISTEN FIRST, THEN TRANSLATE", bg="#1F6FEB"))
            self.after(0, lambda: self.stream_btn.config(state="normal"))
            self.after(0, lambda err=e: messagebox.showerror("Audio Source Error", f"Failed to capture from [{device_id}]: {err}"))

    def _update_vu_meter_loop(self):
        try:
            while not self.audio_queue.empty():
                rms = self.audio_queue.get_nowait()
                level = min(int(rms * 140 * 15), 140)
                color = "#00FF66" if level < 90 else ("#FFCC00" if level < 120 else "#FF4444")
                self.vu_canvas.coords(self.vu_bar, 0, 0, level, 18)
                self.vu_canvas.itemconfig(self.vu_bar, fill=color)
        except Exception:
            pass

        if not self.is_streaming and not self.is_listening_first:
            self.vu_canvas.coords(self.vu_bar, 0, 0, 0, 18)

        self.after(50, self._update_vu_meter_loop)

    def _run_inference_worker(self, audio_data, is_far_field=True, already_denoised=False, raw_fallback=None, extra_channels=None):
        try:
            self.after(0, lambda: self.hud_power_lbl.config(text="AI: TRANSLATING STREAM...", fg="#FFD700"))
            res = self.pipeline.process_audio(
                audio_data,
                is_far_field=is_far_field,
                already_denoised=already_denoised,
                raw_fallback=raw_fallback,
                extra_channels=extra_channels,
                beam_size=1,
            )
            self.after(0, lambda: self._update_display(res))
        except Exception as e:
            self.after(0, lambda err=e: self.roman_hindi_lbl.config(text=f"ERROR: {err}"))
        finally:
            self.after(0, lambda: self.hud_power_lbl.config(text="BATTERY: 98% | LOCAL AI: ACTIVE", fg="#7EE787"))

    def _update_display(self, res):
        text = res["source_chinese"].strip()
        # If chunk is non-Chinese speech or ambient noise, ignore cleanly without wiping HUD/LCD
        if not text:
            status = res.get("detected_dialect", "")
            if status.startswith("IGNORED"):
                self.dialect_info_lbl.config(text=f"Status: {status} (Chinese-only active)")
            return

        hindi = res["romanised_hindi"].strip()
        if not hindi:
            return

        # Push line-by-line onto ESP32-S3 16x2 LCD if Wi-Fi Pod is connected or selected
        if self.active_wifi_mic is not None or self.wifi_ip:
            self._push_to_16x2_lcd(hindi, dialect_tag=res.get("detected_dialect", ""))

        # Append to rolling multi-sentence feeds (keep last 3 full sentences)
        self.live_chinese_feed.append(text)
        if len(self.live_chinese_feed) > 3:
            self.live_chinese_feed.pop(0)

        self.live_trans_feed.append(hindi)
        if len(self.live_trans_feed) > 3:
            self.live_trans_feed.pop(0)

        # 1. Update Chinese speech stream (all 3 recent sentences)
        chinese_display = "\n".join([f"• {c}" for c in self.live_chinese_feed])
        self.chinese_text_lbl.config(text=chinese_display)
        self.dialect_info_lbl.config(text=f"Detected Dialect: {res['detected_dialect']}")
        self.hud_dialect_lbl.config(text=f"TOPOLECT: {res['detected_dialect'][:28]}")

        # 2. Update Tactical LCD: Multi-line rolling feed with latest marked with '>>>'
        lines = []
        for i, s in enumerate(self.live_trans_feed):
            if i == len(self.live_trans_feed) - 1:
                lines.append(f">>> {s}")
            else:
                lines.append(f"    {s}")

        self.roman_hindi_lbl.config(text="\n\n".join(lines))
        self.devanagari_lbl.config(text=f"Latest Devanagari: {res['devanagari_hindi']}")

        turns = res.get("conversation_turn_count", 0)
        self.ctx_turns_lbl.config(text=f"Context Memory: {turns} dialogue turns stored")

        m = res["metrics"]
        nr_ms = m.get('denoise_latency_ms', 0.0)
        ctx_ms = m.get('context_latency_ms', 0.0)
        telemetry = f"LATENCY: NR: {nr_ms}ms | ASR: {m['asr_latency_ms']}ms | CTX: {ctx_ms}ms | NMT: {m['translation_latency_ms']}ms | TOTAL: {m['total_latency_ms']}ms | RTF: {m['real_time_factor']}x"
        self.telemetry_lbl.config(text=telemetry)


if __name__ == "__main__":
    app = StandaloneDeviceSimulator()
    app.mainloop()
