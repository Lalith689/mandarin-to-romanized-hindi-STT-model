"""
End-to-End Hybrid Context-Aware Translation Pipeline (Merged Best-of-Both):
1. Far-field audio capture, AGC & Silero VAD gating (AudioProcessor)
2. Real-time neural speech denoising (DPDFNet4 ONNX via sherpa-onnx)
3. Fast acoustic multi-dialect ASR (SenseVoice-Small INT8) + optional 2-speaker separation (MossFormer2)
4. Conversational context tracking & dialect disambiguation (Qwen2.5-0.5B + DialectNormalizer)
5. Offline neural translation (CTranslate2 NLLB-200 INT8)
6. High-contrast tactical Romanised Hindi (Hinglish) transliteration
"""

import os
import re
import threading
import time
import numpy as np
from typing import Dict, Any, List, Union, Optional, Tuple
from src.audio_processor import AudioProcessor
from src.asr_sensevoice import SenseVoiceASR
from src.dialect_normalizer import DialectNormalizer
from src.translator import MandarinToHindiTranslator
from src.denoiser import DEFAULT_DENOISER_MODEL, load_offline_denoiser
from src.separator import DEFAULT_SEP_MODEL, load_separator

ALLOWED_ZH_LANGS = {"zh", "yue", "minnan", "wuyu", "dialect", ""}
BLOCKED_AUDIO_EVENTS = {"bgm", "laughter", "applause", "cry", "sneeze", "breath", "cough", "sing"}
SINGLE_CHAR_NOISE_FILLERS = set("我啊嗯哦呃诶呀哈喂好行是的")
DANGLING_CLAUSE_ENDINGS = (
    "外面", "里面", "前面", "后面", "上面", "下面", "旁边",
    "看到", "听到", "发现", "觉得", "以为", "准备",
    "把", "被", "给", "让", "对", "看", "在", "有", "和", "跟", "向", "往", "从",
    "的", "了", "着", "而且", "但是", "然后", "如果", "因为", "所以", "就是",
)


def is_valid_chinese(text: str, lang_tag: str = "", event_tag: str = "") -> bool:
    """
    Strict Chinese / Sino-dialect gate:
    - Whitelists ONLY Chinese/dialect language tags (<|zh|>, <|yue|>, <|minnan|>, <|wuyu|>, <|dialect|>)
    - Rejects ALL foreign scripts (English/Latin, Hindi/Devanagari, Japanese Kana, Korean Hangul, Arabic, etc.)
    - Rejects non-speech events (BGM, Cough, Breath, Laughter, etc.) & 1-char noise fillers
    """
    cleaned = re.sub(r"[\s\W_]+", "", text)
    if not cleaned:
        return False

    lang = (lang_tag or "").strip("<|>").lower()
    if lang not in ALLOWED_ZH_LANGS:
        return False

    event = (event_tag or "").strip("<|>").lower()
    if event in BLOCKED_AUDIO_EVENTS:
        return False

    # Reject any non-Chinese scripts immediately
    if re.search(r"[A-Za-z\u0900-\u097f\u3040-\u30ff\uac00-\ud7af\u0600-\u06ff\u0400-\u04ff]", text):
        return False

    cjk_chars = re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]", text)
    cjk = len(cjk_chars)
    if cjk == 0:
        return False
    if cjk == 1 and cjk_chars[0] in SINGLE_CHAR_NOISE_FILLERS:
        return False
    return True


def _cjk_only(s: str) -> str:
    return "".join(re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf0-9]", s))


def stitch_chinese_transcripts(candidates: List[str]) -> str:
    """
    Pieces together valid Chinese transcripts from [Sum, Mic1_L, Mic2_R].
    - Deduplicates identical transcripts.
    - Merges boundary overlaps (>=2 shared CJK chars) when Mic 1 & Mic 2 catch different halves.
    - Otherwise picks the longest, highest-completeness Chinese string (Sum preferred on tie).
    """
    cleaned = []
    seen = set()
    for c in candidates:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            cleaned.append(c)

    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]

    # Start with the longest CJK transcript as anchor (preferring Sum on tie)
    merged = max(cleaned, key=lambda s: (len(_cjk_only(s)), s == cleaned[0]))
    for other in cleaned:
        if other == merged:
            continue
        m_cjk = _cjk_only(merged)
        o_cjk = _cjk_only(other)
        if o_cjk in m_cjk:
            continue
        if m_cjk in o_cjk:
            merged = other
            continue

        # Check suffix of merged == prefix of other (>= 2 Hanzi overlap)
        best_k = 0
        max_k = min(len(m_cjk), len(o_cjk))
        for k in range(max_k, 1, -1):
            if m_cjk[-k:] == o_cjk[:k]:
                best_k = k
                break
        if best_k >= 2:
            # Find where overlap begins inside `other` and append remaining tail
            tail_cjk = o_cjk[best_k:]
            merged = merged.rstrip("。！？!?，, ") + tail_cjk
            continue

        # Check suffix of other == prefix of merged (>= 2 Hanzi overlap)
        best_k = 0
        for k in range(max_k, 1, -1):
            if o_cjk[-k:] == m_cjk[:k]:
                best_k = k
                break
        if best_k >= 2:
            head_cjk = o_cjk[:-best_k]
            merged = head_cjk + merged.lstrip("。！？!?，, ")

    return merged


class DialectSpeechToRomanHindiPipeline:
    def __init__(self,
                 asr_model_dir: str = "models/sensevoice",
                 nllb_model_dir: str = "models/nllb-ct2-int8",
                 qwen_model_dir: str = "models/qwen2.5-0.5b",
                 vad_model_path: str = "models/vad/silero_vad.onnx",
                 denoiser_model_path: str = DEFAULT_DENOISER_MODEL,
                 sep_model_path: str = DEFAULT_SEP_MODEL,
                 enable_denoiser: bool = True,
                 sep_mode: str = "auto",
                 sep_device: str = "auto",
                 enable_context_engine: bool = True,
                 device: str = "cpu"):

        print("="*70)
        print("INITIALIZING UNIFIED HYBRID TACTICAL PIPELINE")
        print("="*70)

        # 1. Audio Processor & VAD
        self.audio_processor = AudioProcessor(
            vad_model_path=vad_model_path,
            sample_rate=16000
        )

        # 1.5 Neural Speech Denoiser (DPDFNet4)
        self.denoiser = load_offline_denoiser(denoiser_model_path, enabled=enable_denoiser)
        if self.denoiser is not None:
            print(f"[+] Neural Denoiser Ready ({self.denoiser.name})!")

        # 2. Fast Acoustic Multi-Dialect ASR (SenseVoice-Small)
        self.asr = SenseVoiceASR(
            model_path=os.path.join(asr_model_dir, "model.int8.onnx"),
            tokens_path=os.path.join(asr_model_dir, "tokens.txt"),
            num_threads=4
        )

        # 2.5 2-Speaker Speech Separator (MossFormer2 - GPU DirectML or explicit 'always' mode)
        self.sep_mode = sep_mode
        self.separator = load_separator(sep_model_path, enabled=(sep_mode != "off"), device=sep_device)
        if self.separator is not None:
            if self.sep_mode == "auto" and self.separator.device_tag == "cpu":
                print("[!] MossFormer2 on CPU takes ~25s/chunk; skipping in auto-mode to keep real-time speed (install onnxruntime-directml or pass sep_mode='always' to force).")
                self.separator = None
            else:
                print(f"[+] 2-Speaker Separator Ready ({self.separator.name}, {self.separator.device_tag}, mode={self.sep_mode})!")

        # 3. Neural Translator (NLLB-200 INT8)
        self.translator = MandarinToHindiTranslator(
            model_dir=nllb_model_dir,
            device=device
        )

        # 4. Context-Aware Qwen Engine (Rolling Conversation Buffer)
        self.enable_context_engine = enable_context_engine
        self.use_context = enable_context_engine
        self.use_denoiser = (self.denoiser is not None)
        self.context_engine = None
        self.conversation_history = []
        self._pending_clause = ""
        self._pending_clause_ts = 0.0
        self._infer_lock = threading.Lock()

        if enable_context_engine and os.path.exists(qwen_model_dir):
            try:
                print(f"[*] Initializing Qwen2.5 Context Engine from {qwen_model_dir}...")
                import transformers
                import torch
                self.qwen_tokenizer = transformers.AutoTokenizer.from_pretrained(qwen_model_dir)
                self.qwen_model = transformers.AutoModelForCausalLM.from_pretrained(
                    qwen_model_dir,
                    torch_dtype=torch.float32
                )
                self.qwen_model.eval()
                self.context_engine = True
                print("[+] Qwen2.5 Context Engine Enabled!")
            except Exception as e:
                print(f"[!] Warning: Could not load Qwen2.5 context engine ({e}). Falling back to rule normalizer.")
                self.context_engine = None

        print("="*70)
        print("[+] COMPLETE 4-IN-1 PIPELINE READY FOR INFERENCE!")
        print("="*70)

    def reset_conversation_history(self):
        """Clears previous conversational memory for a new dialogue session."""
        self.conversation_history = []
        self._pending_clause = ""
        self._pending_clause_ts = 0.0
        print("[*] Conversational context memory cleared.")

    def _merge_clause_context(self, curr_zh: str) -> str:
        """
        <1ms context merger: if the previous sentence within 2.8s ended incomplete
        (no terminal punctuation or dangling preposition/verb), piece them together
        before translating so mid-sentence pauses don't break meaning.
        """
        now = time.perf_counter()
        text = curr_zh.strip()
        if self._pending_clause and (now - self._pending_clause_ts) <= 2.8:
            # Piece together unless the previous was clearly finished
            prev = self._pending_clause.rstrip("，, ")
            if not text.startswith(prev):
                text = f"{prev}，{text}" if not prev.endswith(("。", "！", "？", "!", "?")) else text
            self._pending_clause = ""

        stripped_end = text.rstrip("。！？!?，, ")
        ends_terminal = text.endswith(("。", "！", "？", "!", "?"))
        is_dangling = (not ends_terminal) or stripped_end.endswith(DANGLING_CLAUSE_ENDINGS)
        # Keep short or dangling clauses ready to merge with the immediate next clause
        if is_dangling and len(_cjk_only(text)) <= 18:
            self._pending_clause = stripped_end
            self._pending_clause_ts = now
        else:
            self._pending_clause = ""
        return text

    def disambiguate_with_context(self, raw_chinese: str) -> str:
        """
        Uses Qwen2.5 and conversation history to disambiguate dialect slang and resolve pro-drop.
        Guarded against conversational drifting or hallucinating rephrasings on repeated input.
        """
        if not self.context_engine or not self.conversation_history:
            return raw_chinese

        # If identical sentence is repeated, do not let SLM hallucinate a dialogue reply
        last_turn = self.conversation_history[-1]["text"]
        if raw_chinese.strip() == last_turn.strip():
            return raw_chinese

        import torch
        recent_turns = self.conversation_history[-3:]
        context_str = " | ".join([f"Turn: {t['text']} (Meaning: {t['meaning']})" for t in recent_turns])

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个精确的中文方言整理器。任务：保持原句意字面不变，仅将极度生僻的方言谐音字纠正为正确汉字。"
                    "严禁改写句子，严禁改变原意，严禁当作对话回复，只输出纠错后的同一句话。"
                )
            },
            {
                "role": "user",
                "content": f"当前句子：\"{raw_chinese}\"\n规范汉字："
            }
        ]

        prompt = self.qwen_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.qwen_tokenizer([prompt], return_tensors="pt")

        with torch.no_grad():
            outputs = self.qwen_model.generate(**inputs, max_new_tokens=35, do_sample=False, temperature=0.0)

        normalized = self.qwen_tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
        # Fallback if empty or drifted significantly in length
        if not normalized or len(normalized) > len(raw_chinese) * 2:
            return raw_chinese
        return normalized

    def process_audio(
        self,
        audio_input: Union[str, np.ndarray],
        is_far_field: bool = True,
        speaker: str = "Speaker",
        already_denoised: bool = False,
        raw_fallback: Optional[np.ndarray] = None,
        extra_channels: Optional[List[np.ndarray]] = None,
        beam_size: int = 1,
    ) -> Dict[str, Any]:
        """
        Processes audio through the entire contextual pipeline (thread-safe).
        - If already_denoised=True, skips OfflineDenoiser & VAD re-check for <0.5s live latency.
        - If extra_channels ([Mic1_L, Mic2_R]) are provided, runs 3-stream batch ASR & stitches transcripts.
        """
        with self._infer_lock:
            return self._process_audio_locked(
                audio_input,
                is_far_field=is_far_field,
                speaker=speaker,
                already_denoised=already_denoised,
                raw_fallback=raw_fallback,
                extra_channels=extra_channels,
                beam_size=beam_size,
            )

    def _process_audio_locked(
        self,
        audio_input: Union[str, np.ndarray],
        is_far_field: bool = True,
        speaker: str = "Speaker",
        already_denoised: bool = False,
        raw_fallback: Optional[np.ndarray] = None,
        extra_channels: Optional[List[np.ndarray]] = None,
        beam_size: int = 1,
    ) -> Dict[str, Any]:
        t_start = time.perf_counter()

        # Step 1: Preprocess audio (High-pass + AGC)
        if isinstance(audio_input, str):
            import scipy.io.wavfile as wavfile
            sr, raw_samples = wavfile.read(audio_input)
            if raw_samples.dtype == np.int16:
                samples = raw_samples.astype(np.float32) / 32768.0
            else:
                samples = raw_samples.astype(np.float32)
            if len(samples.shape) > 1:
                samples = samples.mean(axis=1)
        else:
            samples = audio_input.astype(np.float32)
            if len(samples) > 0 and (samples.max() > 1.0 or samples.min() < -1.0):
                samples = samples / 32768.0

        audio_duration = len(samples) / 16000.0

        if already_denoised:
            processed_samples = raw_fallback.astype(np.float32) if raw_fallback is not None else samples
            denoised_samples = samples
            t_audio_prep = time.perf_counter()
            t_denoise_done = t_audio_prep
        else:
            if is_far_field:
                processed_samples = self.audio_processor.preprocess_far_field(samples)
            else:
                processed_samples = samples

            t_audio_prep = time.perf_counter()

            # Step 1.5: Acoustic Voice Activity Gate (Silero VAD)
            has_vad_speech = False
            if len(processed_samples) > 0:
                self.audio_processor.vad.reset()
                self.audio_processor.vad.accept_waveform(np.ascontiguousarray(processed_samples, dtype=np.float32))
                has_vad_speech = self.audio_processor.vad.is_speech_detected()
            if not has_vad_speech:
                t_total_done = time.perf_counter()
                total_ms = (t_total_done - t_start) * 1000.0
                rtf = (total_ms / 1000.0) / max(audio_duration, 0.01)
                return {
                    "audio_duration_sec": round(audio_duration, 2),
                    "source_chinese": "",
                    "normalized_chinese": "",
                    "detected_dialect": "IGNORED (NO HUMAN VOICE / AMBIENT NOISE)",
                    "devanagari_hindi": "",
                    "romanised_hindi": "",
                    "conversation_turn_count": len(self.conversation_history),
                    "metrics": {
                        "denoise_latency_ms": 0.0,
                        "sep_latency_ms": 0.0,
                        "asr_latency_ms": 0.0,
                        "context_latency_ms": 0.0,
                        "translation_latency_ms": 0.0,
                        "total_latency_ms": round(total_ms, 1),
                        "real_time_factor": round(rtf, 3)
                    }
                }

            # Step 1.8: Neural Speech Denoising (DPDFNet4)
            if self.denoiser is not None and self.use_denoiser:
                denoised_samples = self.denoiser.process(processed_samples, 16000)
            else:
                denoised_samples = processed_samples
            t_denoise_done = time.perf_counter()

        # Step 2: Multi-Dialect Acoustic ASR (SenseVoice-Small)
        # Supports 3-stream batch ASR [Sum, Mic1_L, Mic2_R] when dual-mic stereo channels are supplied
        def _transcribe_valid(sig: np.ndarray) -> Tuple[str, str, str]:
            pk = float(np.abs(sig).max()) if len(sig) > 0 else 0.0
            if pk < 1e-4:
                return "", "", ""
            res_asr = self.asr.transcribe(sig, sample_rate=16000)
            return res_asr["text"].strip(), res_asr.get("lang", "").strip(), res_asr.get("event", "").strip()

        raw_chinese, detected_lang, detected_event = "", "", ""
        valid_zh = False
        stream_count_used = 1

        if extra_channels:
            batch_sigs = [denoised_samples] + [ch for ch in extra_channels if len(ch) > 0 and float(np.abs(ch).max()) >= 1e-4]
            if len(batch_sigs) > 1:
                stream_count_used = len(batch_sigs)
                batch_res = self.asr.transcribe_batch(batch_sigs, sample_rate=16000)
                valid_texts = []
                for br in batch_res:
                    t_txt, t_lang, t_ev = br["text"], br["lang"], br["event"]
                    if not detected_lang and t_lang:
                        detected_lang = t_lang
                    if is_valid_chinese(t_txt, t_lang, t_ev):
                        valid_texts.append(t_txt)
                        detected_lang = t_lang or detected_lang
                if valid_texts:
                    raw_chinese = stitch_chinese_transcripts(valid_texts)
                    valid_zh = True

        if not valid_zh and stream_count_used == 1:
            raw_chinese, detected_lang, detected_event = _transcribe_valid(denoised_samples)
            valid_zh = is_valid_chinese(raw_chinese, detected_lang, detected_event)

        t_sep_start = time.perf_counter()

        # Run MossFormer2 if sep_mode=='always' or if overlapped noise/voices prevented clean Chinese solo ASR
        if self.separator is not None and (
            self.sep_mode == "always" or (self.sep_mode == "auto" and not valid_zh)
        ):
            tracks = self.separator.active_tracks(denoised_samples, 16000)
            best_parts = []
            for trk in tracks:
                t_txt, t_lang, t_ev = _transcribe_valid(trk)
                if is_valid_chinese(t_txt, t_lang, t_ev):
                    best_parts.append((t_txt, t_lang))
            if best_parts:
                raw_chinese = stitch_chinese_transcripts([p[0] for p in best_parts])
                detected_lang = best_parts[0][1]
                valid_zh = True

        t_sep_done = time.perf_counter()

        # Fallback to pre-denoised AGC audio if DPDFNet over-suppressed ultra-quiet speech
        if not valid_zh and (self.denoiser is not None or raw_fallback is not None):
            fb_txt, fb_lang, fb_ev = _transcribe_valid(processed_samples)
            if is_valid_chinese(fb_txt, fb_lang, fb_ev):
                raw_chinese, detected_lang, detected_event, valid_zh = fb_txt, fb_lang, fb_ev, True

        t_asr_done = time.perf_counter()

        # Step 2.5: Strict Chinese / Sino Dialect Language Gate
        if not valid_zh:
            t_total_done = time.perf_counter()
            denoise_ms = (t_denoise_done - t_audio_prep) * 1000.0
            sep_ms = (t_sep_done - t_sep_start) * 1000.0
            asr_ms = max(0.0, (t_asr_done - t_denoise_done) * 1000.0 - sep_ms)
            total_ms = (t_total_done - t_start) * 1000.0
            rtf = (total_ms / 1000.0) / max(audio_duration, 0.01)
            reason = f"NON-CHINESE ({detected_lang or detected_event or 'FILTERED'})"
            return {
                "audio_duration_sec": round(audio_duration, 2),
                "source_chinese": "",
                "normalized_chinese": "",
                "detected_dialect": f"IGNORED ({reason})",
                "devanagari_hindi": "",
                "romanised_hindi": "",
                "conversation_turn_count": len(self.conversation_history),
                "metrics": {
                    "denoise_latency_ms": round(denoise_ms, 1),
                    "sep_latency_ms": round(sep_ms, 1),
                    "asr_latency_ms": round(asr_ms, 1),
                    "context_latency_ms": 0.0,
                    "translation_latency_ms": 0.0,
                    "total_latency_ms": round(total_ms, 1),
                    "real_time_factor": round(rtf, 3)
                }
            }

        # Step 3: <1ms Dangling-Clause Context Merger + Optional Qwen2.5 Context
        stitched_chinese = self._merge_clause_context(raw_chinese)
        if self.context_engine and self.use_context and self.conversation_history and stitched_chinese and stitched_chinese not in ['。', '.']:
            normalized_chinese = self.disambiguate_with_context(stitched_chinese)
        else:
            normalized_chinese = stitched_chinese

        t_context_done = time.perf_counter()

        # Step 4: Neural Translation & Transliteration (NLLB-200 + Hinglish engine)
        trans_result = self.translator.translate(normalized_chinese, beam_size=beam_size)

        t_total_done = time.perf_counter()

        # Record to Conversation Memory Buffer (keep last 6 turns)
        if raw_chinese and raw_chinese not in ['。', '.']:
            self.conversation_history.append({
                "speaker": speaker,
                "text": raw_chinese,
                "normalized": normalized_chinese,
                "meaning": trans_result["romanised_hindi"]
            })
            if len(self.conversation_history) > 6:
                self.conversation_history.pop(0)

        denoise_ms = (t_denoise_done - t_audio_prep) * 1000.0
        sep_ms = (t_sep_done - t_sep_start) * 1000.0
        asr_ms = max(0.0, (t_asr_done - t_denoise_done) * 1000.0 - sep_ms)
        context_ms = (t_context_done - t_asr_done) * 1000.0
        nmt_ms = (t_total_done - t_context_done) * 1000.0
        total_ms = (t_total_done - t_start) * 1000.0
        rtf = (total_ms / 1000.0) / max(audio_duration, 0.01)

        return {
            "audio_duration_sec": round(audio_duration, 2),
            "source_chinese": raw_chinese,
            "normalized_chinese": normalized_chinese,
            "detected_dialect": trans_result["detected_dialect"],
            "devanagari_hindi": trans_result["devanagari_hindi"],
            "romanised_hindi": trans_result["romanised_hindi"].upper(),
            "conversation_turn_count": len(self.conversation_history),
            "metrics": {
                "denoise_latency_ms": round(denoise_ms, 1),
                "sep_latency_ms": round(sep_ms, 1),
                "asr_latency_ms": round(asr_ms, 1),
                "context_latency_ms": round(context_ms, 1),
                "translation_latency_ms": round(nmt_ms, 1),
                "total_latency_ms": round(total_ms, 1),
                "real_time_factor": round(rtf, 3)
            }
        }


if __name__ == "__main__":
    p = DialectSpeechToRomanHindiPipeline()
    res1 = p.process_audio("test_samples/outpost_muster_04_farfield_2.5m.wav", is_far_field=True, speaker="Speaker A")
    print("\nTurn 1 Result:", res1['romanised_hindi'])
    res2 = p.process_audio("test_samples/border_patrol_sichuan_01_farfield_2.5m.wav", is_far_field=True, speaker="Speaker B")
    print("Turn 2 Result (Context-Aware):", res2['romanised_hindi'])
