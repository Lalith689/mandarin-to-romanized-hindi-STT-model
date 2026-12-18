"""
Offline Dialect-Aware ASR Module using Alibaba Tongyi SenseVoice-Small (INT8 ONNX via sherpa-onnx).
High-speed speech recognition specifically trained on Chinese dialects (Southwestern, Sichuanese, Yue, etc.)
and multi-lingual speech with emotion & audio event detection.
"""

import os
import numpy as np
import sherpa_onnx
from typing import Dict, Any, List, Union


class SenseVoiceASR:
    def __init__(self, 
                 model_path: str = "models/sensevoice/model.int8.onnx",
                 tokens_path: str = "models/sensevoice/tokens.txt",
                 num_threads: int = 4,
                 language: str = "auto",
                 use_itn: bool = True):
        
        self.model_path = os.path.abspath(model_path)
        self.tokens_path = os.path.abspath(tokens_path)

        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"SenseVoice model not found: {self.model_path}")
        if not os.path.exists(self.tokens_path):
            raise FileNotFoundError(f"SenseVoice tokens not found: {self.tokens_path}")

        print(f"[*] Initializing SenseVoice ASR (INT8 ONNX, threads={num_threads})...")
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=self.model_path,
            tokens=self.tokens_path,
            num_threads=num_threads,
            language=language,
            use_itn=use_itn
        )
        print("[+] SenseVoice ASR Loaded Successfully!")

    def transcribe(self, audio_data: Union[np.ndarray, str], sample_rate: int = 16000) -> Dict[str, Any]:
        """
        Transcribes speech from numpy float32 array or WAV file path.
        Returns recognized Chinese text, detected language, emotion, audio events, and duration.
        """
        if isinstance(audio_data, str):
            # Load audio file via sherpa_onnx or scipy
            import scipy.io.wavfile as wavfile
            sr, samples = wavfile.read(audio_data)
            if samples.dtype == np.int16:
                samples = samples.astype(np.float32) / 32768.0
            if len(samples.shape) > 1:
                samples = samples.mean(axis=1) # stereo to mono
            sample_rate = sr
        else:
            samples = audio_data.astype(np.float32)
            if samples.max() > 1.0 or samples.min() < -1.0:
                samples = samples / 32768.0

        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self.recognizer.decode_stream(stream)
        
        text = stream.result.text.strip()
        lang = getattr(stream.result, "lang", "").strip()
        event = getattr(stream.result, "event", "").strip()
        emotion = getattr(stream.result, "emotion", "").strip()
        duration_sec = len(samples) / sample_rate

        return {
            "text": text,
            "lang": lang,
            "event": event,
            "emotion": emotion,
            "duration_sec": round(duration_sec, 2),
            "sample_rate": sample_rate
        }

    def transcribe_batch(self, audio_list: List[np.ndarray], sample_rate: int = 16000) -> List[Dict[str, Any]]:
        """
        Batch-decodes multiple audio streams (e.g. [Sum, Mic1_L, Mic2_R]) simultaneously
        via sherpa-onnx decode_streams() for minimal latency (<270ms for 3 streams).
        """
        if not audio_list:
            return []

        streams = []
        durations = []
        for audio_data in audio_list:
            samples = np.ascontiguousarray(audio_data, dtype=np.float32).reshape(-1)
            if len(samples) > 0 and (samples.max() > 1.0 or samples.min() < -1.0):
                samples = samples / 32768.0
            s = self.recognizer.create_stream()
            s.accept_waveform(sample_rate, samples)
            streams.append(s)
            durations.append(round(len(samples) / sample_rate, 2))

        self.recognizer.decode_streams(streams)

        results = []
        for s, dur in zip(streams, durations):
            results.append({
                "text": s.result.text.strip(),
                "lang": getattr(s.result, "lang", "").strip(),
                "event": getattr(s.result, "event", "").strip(),
                "emotion": getattr(s.result, "emotion", "").strip(),
                "duration_sec": dur,
                "sample_rate": sample_rate,
            })
        return results


if __name__ == "__main__":
    asr = SenseVoiceASR()
    # Test with synthetic tone (silence check)
    dummy_audio = np.zeros(16000 * 2, dtype=np.float32)
    res = asr.transcribe(dummy_audio)
    print("Dummy audio transcription test:", res)
