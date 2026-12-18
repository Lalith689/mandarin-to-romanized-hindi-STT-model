# Offline Mandarin & Multi-Dialect -> Romanised Hindi (Hinglish) STT + Translation System

Offline, low-latency speech recognition, noise cancellation, multi-stream dialect stitching, and Chinese-to-Romanised Hindi (Hinglish) translation pipeline — supporting both a **fast CPU / ESP32-S3 / Jetson stack (`SenseVoice + NLLB-200`)** and a **GPU 18-Dialect stack (`ASLP-lab/CN-MultiDialect-ASR`)**.

---

## Key Capabilities
1. **3-Stage Acoustic Frontend (`src/audio_processor.py`, `src/beamformer.py`, `src/denoiser.py`, `src/vad.py`):**
   - Dual-microphone `DualMicBeamformer` (`sum`, `cardioid`, `nlms`, `left`, `right`) for ESP32-S3 stereo `I2S` streams.
   - `80 Hz` Butterworth high-pass filter, `StreamingAGC`, and real-time `DPDFNet4` neural speech denoising (`models/denoiser/dpdfnet4.onnx`).
   - `Silero VAD` speech segmentation with pre-roll buffer (`320 ms`) to avoid clipping initial syllables.
2. **Overlapped Speech Separation (`src/separator.py`):**
   - Optional `MossFormer2` 2-speaker separation (`sep_mode="auto" | "always" | "off"`).
3. **Strict Chinese-Only Gate (`is_valid_chinese` & `is_chinese_or_dialect`):**
   - Whitelists Mandarin & Chinese regional dialects (`zh`, `yue`, `minnan`, `wuyu`, `dialect`) and rejects non-Chinese languages, foreign scripts, and non-speech audio events (`BGM`, `Cough`, `Laughter`, etc.).
4. **Dual ASR Backends:**
   - **Fast CPU / Edge Stack (`src/asr_sensevoice.py` + `src/pipeline.py`):** `SenseVoice-Small INT8` (`sherpa-onnx`) with **3-stream batch decoding (`[Sum, Mic1_L, Mic2_R]`)** and transcript stitching (`stitch_chinese_transcripts`).
   - **GPU Multi-Dialect Stack (`src/asr_cn_multidialect.py` + `run_gpu_multidialect.py`):** `ASLP-lab/CN-MultiDialect-ASR` (`Qwen3-ASR-1.7B` CPT+SFT+OPSD in `torch.bfloat16` on CUDA GPUs, covering Mandarin, Cantonese, and 18 Chinese dialects).
5. **Dialect Normalization & Offline Romanised Hindi (`src/dialect_normalizer.py`, `src/translator.py`, `src/transliterate.py`):**
   - 60-entry tactical & regional dialect dictionary (Southwestern, Central Plains, Northwestern/Lan-Yin, PLA field terms & ASR homophone corrections).
   - Offline `NLLB-200 CT2 INT8` translation (`models/nllb-ct2-int8`) -> Devanagari + tactical Romanised Hinglish transliteration.
6. **Hardware Support (`firmware/esp32s3_udp_translator/`, `src/esp32_mic.py`, `src/display_serial.py`):**
   - ESP32-S3 Wi-Fi UDP (`port 5005`) / USB Serial dual-mic pod firmware + `16x2` / `20x4` LCD output + Standalone Desktop/Laptop GUI (`src/standalone_gui.py`).

---

## Quick Start

### 1. Install Dependencies & Download Weights
*(Large binary weights `>100 MB` are excluded from git and downloaded automatically via `download_models.py`.)*

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python download_models.py
```

For the **GPU 18-Dialect ASR** runner (`8 GB+ VRAM` NVIDIA GPU), use a separate `.venv-gpu` environment:
```bash
python -m venv .venv-gpu
# Install CUDA PyTorch (e.g., cu126), then:
pip install -r requirements-gpu.txt
python download_models.py --with-gpu-asr
```

### 2. Run Modes

**CPU / ESP32-S3 Stack (`run_translator.py`):**
```bash
python run_translator.py --benchmark              # Test 2.5m far-field border dialect WAVs
python run_translator.py --live                   # Live laptop microphone -> terminal HUD
python run_translator.py --wifi 192.168.4.1       # Live ESP32-S3 dual-mic pod over Wi-Fi UDP
python run_translator.py --gui                    # Launch Standalone Simulator / HUD GUI
python src/system_diagnostic.py                   # Run end-to-end health & asset check
```

**GPU `ASLP-lab/CN-MultiDialect-ASR` Stack (`run_gpu_multidialect.py`):**
```bash
python run_gpu_multidialect.py --benchmark        # Benchmark 4 far-field dialect samples on GPU
python run_gpu_multidialect.py --live             # Live laptop mic -> GPU terminal HUD
python run_gpu_multidialect.py --gui              # Live laptop screen HUD window
```

---

## Repository Structure
- `src/` — Core ASR, beamformer, denoiser, VAD, separator, dialect normalizer, NMT translator, ESP32 UDP/serial bridge, and GUI modules.
- `firmware/esp32s3_udp_translator/` — Arduino firmware for dual-`I2S` mic ESP32-S3 pod over Wi-Fi UDP.
- `test_samples/` — Clean & 2.5m far-field Sichuan/Henan/border tactical audio test WAVs.
- `run_translator.py` — Unified CLI/GUI runner for the CPU/ESP32/SenseVoice pipeline.
- `run_gpu_multidialect.py` — Laptop/GPU runner for `ASLP-lab/CN-MultiDialect-ASR`.
- `download_models.py` — Fetches model weights from Hugging Face and `sherpa-onnx` releases.
