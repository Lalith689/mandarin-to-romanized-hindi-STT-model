"""
Head-to-Head Jetson Orin Nano Super Efficiency Benchmark Harness.

Run identically on both branches ('jetson/funasr-nano' vs 'jetson/qwen3-asr') against
a folder of WAV clips (or single WAV) to measure:
  - Stage timings: dsp_ms, lid_ms, asr_ms, mt_ms, hinglish_ms, total_ms
  - RTF (Real-Time Factor) & % utterances within the 5.0 s hard latency cap
  - Peak process RSS memory (MB)
Outputs a JSON summary file for clean side-by-side comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.jetson_pipeline import JetsonBorderTranslatorPipeline, PipelineConfig
from src.security_offline import enforce_offline_env

enforce_offline_env()


def _load_wav_mono_16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1:
        pcm = pcm.reshape(-1, n_ch)[:, 0]
    if sr != 16000 and pcm.size > 0:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, 16000)
        pcm = resample_poly(pcm, 16000 // g, sr // g).astype(np.float32)
    return pcm


def _peak_rss_mb() -> float:
    try:
        import resource
        # On Linux ru_maxrss is KiB
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        return 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Jetson 1-Mic Border Pipeline")
    ap.add_argument("wav_dir", help="Directory containing test .wav files (or single .wav path)")
    ap.add_argument("--provider", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--no-tibetan", action="store_true")
    ap.add_argument("--max-latency", type=float, default=5.0)
    ap.add_argument("--out-json", default="benchmark_result.json")
    args = ap.parse_args()

    target = Path(args.wav_dir)
    wavs: List[Path] = [target] if target.is_file() else sorted(target.rglob("*.wav"))
    if not wavs:
        print(f"No .wav files found at {target}", file=sys.stderr)
        return 1

    cfg = PipelineConfig(
        provider=args.provider,
        enable_tibetan=not args.no_tibetan,
        max_latency_s=args.max_latency,
    )
    pipe = JetsonBorderTranslatorPipeline(cfg)

    rows: List[Dict] = []
    for wf in wavs:
        audio = _load_wav_mono_16k(wf)
        dur_s = len(audio) / 16000.0
        res = pipe.process_utterance(audio, sr=16000)
        rtf = (res.total_ms / 1000.0) / max(dur_s, 1e-3)
        row = {
            "file": str(wf.name),
            "audio_s": round(dur_s, 2),
            "accepted": res.accepted,
            "route": res.route,
            "iso": res.iso,
            "raw": res.raw_transcript,
            "hinglish": res.hinglish,
            "reason": res.reason,
            "timings_ms": {k: round(v, 1) for k, v in res.timings_ms.items()},
            "total_ms": round(res.total_ms, 1),
            "rtf": round(rtf, 3),
            "within_budget": res.within_budget,
        }
        rows.append(row)
        print(f"[{wf.name}] {res.route}:{res.iso} | {res.total_ms:.0f} ms (RTF {rtf:.2f}) | {res.hinglish or res.reason}")

    latencies = [r["total_ms"] for r in rows]
    summary = {
        "asr_backend": pipe.zh_asr.backend_name,
        "provider": args.provider,
        "clips": len(rows),
        "accepted": sum(1 for r in rows if r["accepted"]),
        "within_5s_pct": round(100.0 * sum(1 for r in rows if r["within_budget"]) / len(rows), 1),
        "avg_ms": round(float(np.mean(latencies)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "max_ms": round(float(np.max(latencies)), 1),
        "peak_rss_mb": _peak_rss_mb(),
        "results": rows,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {args.out_json} | Backend={summary['asr_backend']} | Avg={summary['avg_ms']} ms | P95={summary['p95_ms']} ms | <=5s={summary['within_5s_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
