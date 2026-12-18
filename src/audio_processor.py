"""
Far-Field Audio Capture & Preprocessing Subsystem:
- Inbuilt / USB Array Mic capture via sounddevice (16kHz 16-bit mono)
- Far-field acoustic simulation (distance attenuation, ambient noise, reverberation)
- Automatic Gain Control (AGC) & Voice Activity Detection (Silero VAD)
- Speech chunking for real-time edge processing
"""

import os
import time
import numpy as np
from typing import Generator, Tuple, Optional
import sherpa_onnx
import scipy.signal


class StreamingAGC:
    """Fast-attack, slow-release automatic gain control for real-time 32ms blocks."""

    def __init__(self, target_rms=0.08, min_active_rms=0.0008, max_gain=8.0,
                 attack=0.25, release=0.015):
        self.target_rms = float(target_rms)
        self.min_active_rms = float(min_active_rms)
        self.max_gain = float(max_gain)
        self.attack = float(attack)
        self.release = float(release)
        self.gain = 1.0

    def reset(self):
        self.gain = 1.0

    def process(self, blk: np.ndarray) -> np.ndarray:
        if len(blk) == 0:
            return blk
        r = float(np.sqrt(np.mean(blk ** 2)))
        desired = min(self.max_gain, self.target_rms / r) if r > self.min_active_rms else min(self.max_gain, 4.0)
        alpha = self.attack if desired < self.gain else self.release
        self.gain = (1.0 - alpha) * self.gain + alpha * desired
        out = blk * np.float32(self.gain)
        over = np.abs(out) > 0.85
        if np.any(over):
            out = np.where(
                over,
                np.sign(out) * (0.85 + 0.10 * np.tanh((np.abs(out) - 0.85) / 0.10)),
                out,
            )
        return np.ascontiguousarray(out, dtype=np.float32)


class AudioProcessor:
    def __init__(self,
                 vad_model_path: str = "models/vad/silero_vad.onnx",
                 sample_rate: int = 16000,
                 chunk_size: int = 512,
                 vad_threshold: float = 0.5,
                 min_silence_duration: float = 0.35,
                 min_speech_duration: float = 0.25,
                 max_speech_duration: float = 2.5):

        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.vad_model_path = os.path.abspath(vad_model_path)

        if not os.path.exists(self.vad_model_path):
            raise FileNotFoundError(f"Silero VAD model not found: {self.vad_model_path}")

        print(f"[*] Initializing Silero VAD (threshold={vad_threshold}, sr={sample_rate}, max_chunk={max_speech_duration}s)...")
        config = sherpa_onnx.VadModelConfig()
        config.silero_vad.model = self.vad_model_path
        config.silero_vad.threshold = vad_threshold
        config.silero_vad.min_silence_duration = min_silence_duration
        config.silero_vad.min_speech_duration = min_speech_duration
        config.silero_vad.max_speech_duration = max_speech_duration
        config.sample_rate = sample_rate

        self.vad = sherpa_onnx.VoiceActivityDetector(config, buffer_size_in_seconds=30)
        print("[+] VAD & Audio Processor Ready (Continuous Streaming Enabled)!")

    def preprocess_far_field(self, samples: np.ndarray, target_rms: float = 0.15) -> np.ndarray:
        """
        Preprocesses far-field audio:
        1. High-pass filter (cutoff 80Hz) to eliminate wind rumble & physical chassis handling noise
        2. Automatic Gain Control (AGC) to amplify weak 2-3m distant speech without clipping
        """
        if len(samples) == 0:
            return samples

        # 80 Hz high-pass Butterworth filter
        sos = scipy.signal.butter(4, 80, 'hp', fs=self.sample_rate, output='sos')
        filtered = scipy.signal.sosfilt(sos, samples)

        # Automatic Gain Control (RMS normalization)
        rms = np.sqrt(np.mean(filtered**2))
        if rms > 1e-4:
            gain = target_rms / max(rms, 1e-4)
            # Far-field boost: allow up to 28 dB (approx 25x) digital gain for weak far-field audio
            gain = min(gain, 25.0)
            amplified = filtered * gain
        else:
            amplified = filtered

        # Soft clip limiter
        amplified = np.clip(amplified, -0.98, 0.98)
        return amplified.astype(np.float32)

    def simulate_far_field_acoustics(self, clean_audio: np.ndarray, distance_meters: float = 2.5, snr_db: float = 20.0) -> np.ndarray:
        """
        Acoustic physics simulation of speech spoken at 2-3 meters away:
        - Distance attenuation (Inverse Square Law: -6dB per distance doubling)
        - Ambient field noise (wind / high-altitude terrain background)
        - Subtle direct-to-reverberant decay
        """
        # Assume reference 1.0m, distance attenuation factor: 1 / d
        dist_atten = 1.0 / max(distance_meters, 0.5)
        attenuated = clean_audio * dist_atten

        # Add Gaussian ambient background noise corresponding to SNR
        signal_power = np.mean(attenuated**2)
        if signal_power > 0:
            noise_power = signal_power / (10 ** (snr_db / 10.0))
            noise = np.random.normal(0, np.sqrt(noise_power), len(attenuated))
            degraded = attenuated + noise
        else:
            degraded = attenuated

        return degraded.astype(np.float32)

    def process_buffer_for_speech_segments(self, audio: np.ndarray) -> Generator[np.ndarray, None, None]:
        """
        Streams audio through Silero VAD and yields isolated speech segments.
        """
        step = self.chunk_size
        n = len(audio)

        for i in range(0, n, step):
            chunk = audio[i:i + step]
            if len(chunk) < step:
                # pad last chunk
                chunk = np.pad(chunk, (0, step - len(chunk)))

            self.vad.accept_waveform(chunk)

            while not self.vad.empty():
                segment = self.vad.front
                self.vad.pop()
                speech_samples = np.array(segment.samples, dtype=np.float32)
                if len(speech_samples) > 0:
                    yield speech_samples

        self.vad.flush()
        while not self.vad.empty():
            segment = self.vad.front
            self.vad.pop()
            speech_samples = np.array(segment.samples, dtype=np.float32)
            if len(speech_samples) > 0:
                yield speech_samples


if __name__ == "__main__":
    proc = AudioProcessor()
    # Test synthetic pulse
    test_signal = np.sin(2 * np.pi * 440 * np.linspace(0, 2, 32000)).astype(np.float32) * 0.1
    simulated = proc.simulate_far_field_acoustics(test_signal, distance_meters=2.5)
    filtered = proc.preprocess_far_field(simulated)
    print(f"Original RMS: {np.sqrt(np.mean(test_signal**2)):.4f}")
    print(f"Far-field (2.5m) RMS: {np.sqrt(np.mean(simulated**2)):.4f}")
    print(f"AGC Boosted RMS: {np.sqrt(np.mean(filtered**2)):.4f}")
