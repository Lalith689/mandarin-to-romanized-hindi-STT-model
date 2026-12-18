"""
Generates authentic Chinese speech audio test samples representing border conversations.
Uses edge-tts with native dialect voices (Shaanxi, Sichuanese/Regional, Putonghua male/female).
Applies 2.5m far-field acoustic modeling and exports 16kHz mono WAV files.
"""

import os
import asyncio
import subprocess
import edge_tts
import numpy as np
import scipy.io.wavfile as wavfile
from src.audio_processor import AudioProcessor

SAMPLE_DIALOGUES = [
    {
        "id": "border_patrol_sichuan_01",
        "speaker": "Guard A (Southwestern/Sichuanese)",
        "voice": "zh-CN-YunxiNeural", # Expressive conversational
        "chinese": "你干啥子？快点顶上去，把铁丝网扎好！",
        "expected_meaning": "What are you doing? Move up quickly and fix the barbed wire!",
        "dialect": "Southwestern Mandarin (Sichuan/Yunnan)"
    },
    {
        "id": "border_sentry_henan_02",
        "speaker": "Guard B (Central Plains/Shaanxi)",
        "voice": "zh-CN-shaanxi-XiaoniNeural", # Shaanxi / Central Plains dialect voice
        "chinese": "中不中？队长让俺俩在哨所守着，看对面有没有前推。",
        "expected_meaning": "Agreed? Captain told us two to guard at the post and watch if the other side is pushing forward.",
        "dialect": "Central Plains Mandarin (Shaanxi/Henan)"
    },
    {
        "id": "tactical_drone_alert_03",
        "speaker": "Patrol Officer (Tactical Command)",
        "voice": "zh-CN-YunjianNeural", # Military / commanding male
        "chinese": "咋个办？对面无人机飞过实控线了，赶紧报告！",
        "expected_meaning": "What should we do? Their drone crossed the LAC, report immediately!",
        "dialect": "Southwestern Mandarin / Tactical"
    },
    {
        "id": "outpost_muster_04",
        "speaker": "Sentry (Southwestern border)",
        "voice": "zh-CN-YunyangNeural", # Radio communication style
        "chinese": "要得，老子马上去三号哨所集合，准备巡逻。",
        "expected_meaning": "Understood, I am going to Outpost 3 immediately to assemble and prepare for patrol.",
        "dialect": "Southwestern Mandarin"
    }
]


async def generate_samples():
    os.makedirs("test_samples", exist_ok=True)
    processor = AudioProcessor()

    print("[*] Generating Border Mandarin Speech Audio Samples...")
    
    for item in SAMPLE_DIALOGUES:
        mp3_path = f"test_samples/{item['id']}_raw.mp3"
        clean_wav = f"test_samples/{item['id']}_clean.wav"
        far_field_wav = f"test_samples/{item['id']}_farfield_2.5m.wav"

        print(f"\n[+] Synthesizing: {item['id']}")
        print(f"    Text: {item['chinese']}")
        print(f"    Voice: {item['voice']} ({item['dialect']})")

        # Synthesize via edge-tts
        communicate = edge_tts.Communicate(item["chinese"], item["voice"])
        await communicate.save(mp3_path)

        # Convert to 16kHz mono WAV using ffmpeg
        subprocess.run([
            "ffmpeg", "-i", mp3_path,
            "-ar", "16000",
            "-ac", "1",
            clean_wav,
            "-y"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        # Read back with scipy.io.wavfile
        sr, samples = wavfile.read(clean_wav)
        samples = samples.astype(np.float32) / 32768.0

        # Apply 2.5 meters far-field acoustic model (distance attenuation + field noise)
        far_field_samples = processor.simulate_far_field_acoustics(samples, distance_meters=2.5, snr_db=22.0)
        wavfile.write(far_field_wav, 16000, (far_field_samples * 32767).astype(np.int16))

        print(f"    Saved: {far_field_wav} (2.5m far-field acoustic simulation)")

        # Cleanup raw mp3
        if os.path.exists(mp3_path):
            os.remove(mp3_path)

    print("\n[+] All audio test samples generated in 'test_samples/' directory!")


if __name__ == "__main__":
    asyncio.run(generate_samples())
