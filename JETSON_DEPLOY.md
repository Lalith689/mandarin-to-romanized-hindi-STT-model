# Jetson Orin Nano Super 8 GB — Air-Gapped Border Deployment

Two isolated branches let you benchmark both Chinese border-dialect ASR engines cleanly without touching `main`:

- **`jetson/funasr-nano`**: Primary Chinese ASR = `Fun-ASR-Nano-2512 INT8` (`sherpa-onnx` CUDA, 7 dialect groups + 26 regional accents)
- **`jetson/qwen3-asr`**: Primary Chinese ASR = `Qwen3-ASR-0.6B INT8` (`sherpa-onnx` CUDA, 30 languages + 22 dialects incl. Sichuan, Yunnan, Gansu, Ningxia, Shaanxi, Guizhou, Henan)

Both branches share:
- **1-mic mono front-end**: `highpass_120hz` -> `DPDFNet4` denoiser -> `Silero VAD v5` -> acoustic energy gate
- **Strict India–China Border LID**: `VoxLingua107` (87 MB ONNX) keeping **ONLY Chinese dialects + Tibetan (`bo`)**, hard-dropping Nepali, Assamese, Burmese, Hindi, English, Japanese, Russian, and European chatter
- **Tibetan Fallback**: `openpecha/op-whisper_small-ft-v2` quantized to `CTranslate2 INT8` (`~250 MB`) + `pyewts`
- **Translator**: `tencent/Hy-MT3-1.8B-Q4_K_M.gguf` (`1.35 GB` via `llama.cpp` CUDA) with Tactical Glossary & RAM-only rolling context
- **Hinglish**: Ohala right-to-left schwa deletion + tactical LAC lexicon overrides
- **Security**: `HF_HUB_OFFLINE=1`, zero disk transcript logs (`EphemeralMemoryBuffer`), optional PSK `HMAC-SHA256` UDP framing (`SNYPTR_PSK_HEX`), and `deploy/jetson_setup_airgap.sh` firewall kill-switch

## Jetson Step-by-Step Test & Winner Selection

```bash
# 1. On connected setup machine (or Jetson before air-gapping), stage models:
git checkout jetson/funasr-nano
pip install -r requirements_jetson.txt
# On Jetson Orin Nano (JetPack 6.2 CUDA 12.6), install CUDA sherpa-onnx + CUDA llama-cpp-python:
# pip install sherpa-onnx==1.12.32+cuda -f https://k2-fsa.github.io/sherpa/onnx/cuda.html
python scripts/stage_offline_models.py
python scripts/benchmark_jetson.py test_clips/ --provider cuda --out-json bench_funasr_nano.json

# 2. Switch to Branch 2 and run the exact same benchmark:
git checkout jetson/qwen3-asr
python scripts/stage_offline_models.py
python scripts/benchmark_jetson.py test_clips/ --provider cuda --out-json bench_qwen3_asr.json

# 3. Harden Jetson & cut off internet before field run:
bash deploy/jetson_setup_airgap.sh
python -m src.jetson_pipeline --provider cuda
```
