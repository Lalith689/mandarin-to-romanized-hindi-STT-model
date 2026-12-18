import sounddevice as sd
import numpy as np

print("Default input device:", sd.default.device[0])
print("\nAvailable Input Devices:")
devices = sd.query_devices()
for i, d in enumerate(devices):
    if d['max_input_channels'] > 0:
        print(f"[{i}] {d['name']} | Max In: {d['max_input_channels']} | Host API: {d['hostapi']} | SR: {d['default_samplerate']}")

# Test recording 1 second from default mic to check RMS
print("\nRecording 1 second test from default mic...")
try:
    rec = sd.rec(int(16000 * 1.0), samplerate=16000, channels=1, dtype='float32')
    sd.wait()
    rms = np.sqrt(np.mean(rec**2))
    peak = np.max(np.abs(rec))
    print(f"Recorded 1s! RMS level: {rms:.6f}, Peak level: {peak:.6f}")
    if rms < 1e-4:
        print("WARNING: RMS is near zero! Microphone might be muted, volume is zero, or privacy settings are blocking access.")
    else:
        print("Microphone is picking up audio normally!")
except Exception as e:
    print("Error recording:", e)
