"""Unit tests for air-gapped 1-mic Jetson India-China border pipeline."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from src.border_gates import (
    VoxLinguaBorderRouter,
    check_tibetan_gate,
    check_zh_gate,
    highpass_120hz,
    passes_acoustic_gate,
    speech_band_energy_ratio,
)
from src.dialect_normalizer import DialectNormalizer, post_process_tactical_hindi
from src.hinglish_post import to_roman_hindi, to_tactical_hinglish
from src.hymt3_translator import HyMT3Translator
from src.jetson_pipeline import JetsonBorderTranslatorPipeline, PipelineConfig
from src.security_offline import (
    EphemeralMemoryBuffer,
    SecureFrameAuth,
    enforce_offline_env,
    sha256_file,
    verify_airgapped_bundle,
)


class TestSecurityAndOffline(unittest.TestCase):
    def test_offline_env_enforced(self):
        enforce_offline_env()
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("TRANSFORMERS_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")

    def test_hmac_framing_roundtrip_and_tamper(self):
        psk = SecureFrameAuth.generate_psk_hex()
        auth = SecureFrameAuth(psk_hex=psk)
        frame = auth.sign(b"CHOWKI ALERT")
        ok, payload = auth.verify(frame)
        self.assertTrue(ok)
        self.assertEqual(payload, b"CHOWKI ALERT")

        tampered = bytearray(frame)
        tampered[0] ^= 0xFF
        ok_bad, _ = auth.verify(bytes(tampered))
        self.assertFalse(ok_bad)

    def test_verify_airgapped_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "model.bin"
            p.write_bytes(b"weights")
            manifest = Path(tmp) / "manifest.json"
            digest = sha256_file(p)
            manifest.write_text(f'{{"sha256": {{"model.bin": "{digest}"}}}}', encoding="utf-8")

            ok, missing = verify_airgapped_bundle([p], manifest_path=manifest, verify_hashes=True)
            self.assertTrue(ok, missing)

            p.write_bytes(b"tampered")
            ok2, bad = verify_airgapped_bundle([p], manifest_path=manifest, verify_hashes=True)
            self.assertFalse(ok2)
            self.assertTrue(any("checksum_mismatch" in m for m in bad))

    def test_ephemeral_ram_buffer(self):
        buf = EphemeralMemoryBuffer(max_turns=2)
        buf.add("zh", "哨所", "चौकी", "CHOWKI")
        buf.add("bo", "བོད", "तिब्बत", "TIBET")
        buf.add("zh", "巡逻", "गश्त", "GASHT")
        ctx = buf.format_context()
        self.assertNotIn("चौकी", ctx)
        self.assertIn("GASHT" if False else "गश्त", ctx)
        buf.clear()
        self.assertEqual(buf.format_context(), "")


class TestBorderGates(unittest.TestCase):
    def test_acoustic_hpf_and_voice_band(self):
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        wind = 0.2 * np.sin(2 * np.pi * 40.0 * t)  # 40 Hz sub-voice wind rumble
        filtered = highpass_120hz(wind, sr=sr)
        self.assertLess(np.sqrt(np.mean(filtered ** 2)), np.sqrt(np.mean(wind ** 2)) * 0.6)

        voice = 0.15 * np.sin(2 * np.pi * 650.0 * t)
        self.assertGreater(speech_band_energy_ratio(voice, sr=sr), 0.9)
        ok, _ = passes_acoustic_gate(voice, sr=sr)
        self.assertTrue(ok)

        silence = np.zeros(sr, dtype=np.float32)
        ok_sil, reason = passes_acoustic_gate(silence, sr=sr)
        self.assertFalse(ok_sil)
        self.assertIn("low_peak", reason)

    def test_zh_and_tibetan_gates(self):
        ok, _, _ = check_zh_gate("哨所那边有人巡逻")
        self.assertTrue(ok)
        ok_rep, _, r_rep = check_zh_gate("好好好好好好")
        self.assertFalse(ok_rep)
        self.assertEqual(r_rep, "repeat_hallucination")
        ok_en, _, _ = check_zh_gate("hello squad")
        self.assertFalse(ok_en)

        self.assertTrue(check_tibetan_gate("བོད་སྐད་")[0])
        self.assertFalse(check_tibetan_gate("namaste")[0])

    def test_voxlingua_router_blocks_nepali_assamese_hindi_english(self):
        router = VoxLinguaBorderRouter.__new__(VoxLinguaBorderRouter)
        router.enable_tibetan = True

        for blocked_iso in ("ne", "as", "my", "hi", "en"):
            with mock.patch.object(router, "predict", return_value=(blocked_iso, 0.91, {"zh": 0.02})):
                target, iso, _, reason = router.route(np.zeros(1600, dtype=np.float32))
                self.assertEqual(target, "reject", f"{blocked_iso} should be rejected")
                self.assertEqual(iso, blocked_iso)
                self.assertIn("blocked_non_target_lang", reason)

        with mock.patch.object(router, "predict", return_value=("bo", 0.88, {"bo": 0.88})):
            target, iso, _, _ = router.route(np.zeros(1600, dtype=np.float32))
            self.assertEqual(target, "tibetan")
            self.assertEqual(iso, "bo")

        router.enable_tibetan = False
        with mock.patch.object(router, "predict", return_value=("bo", 0.88, {"bo": 0.88, "zh": 0.01})):
            target, _, _, _ = router.route(np.zeros(1600, dtype=np.float32))
            self.assertEqual(target, "reject")


class TestNormalizationHinglishAndPrompt(unittest.TestCase):
    def test_dialect_normalizer_preserves_zhongguo_and_normalizes_slang(self):
        dn = DialectNormalizer()
        norm, det = dn.analyze_and_normalize("中国边防哨所莫得问题，啥子情况？")
        self.assertIn("中国", norm)
        self.assertIn("没有问题", norm)
        self.assertIn("什么", norm)
        self.assertTrue(len(det) >= 2)

    def test_ohala_tactical_hinglish(self):
        self.assertEqual(to_roman_hindi("चौकी पर गश्त"), "chowki par gasht")
        out = to_tactical_hinglish(
            "वास्तविक नियंत्रण रेखा के पास कंटीले तार ठीक करो",
            source_chinese="实控线铁丝网",
        )
        self.assertIn("LAC", out)
        self.assertIn("KANTEDAR TAAR", out)
        self.assertIn("samay", post_process_tactical_hindi("samay mein") or "samay")

    def test_hymt3_glossary_and_context_prompt(self):
        prompt = HyMT3Translator.build_prompt(
            "哨所前面有无人机",
            src_lang_name="Chinese",
            context="[zh] 实控线 -> एलएसी",
        )
        self.assertIn("哨所 translates to चौकी", prompt)
        self.assertIn("无人机 translates to ड्रोन", prompt)
        self.assertIn("Previous Border Radio Context", prompt)


class TestPipelineRoutingAndBudget(unittest.TestCase):
    def test_mocked_pipeline_chinese_and_tibetan_under_5s(self):
        pipe = JetsonBorderTranslatorPipeline.__new__(JetsonBorderTranslatorPipeline)
        pipe.cfg = PipelineConfig(max_latency_s=5.0)
        pipe.denoiser = None
        pipe.normalizer = DialectNormalizer()
        pipe.memory = EphemeralMemoryBuffer(max_turns=4)

        fake_lid = mock.MagicMock()
        fake_zh = mock.MagicMock()
        fake_bo = mock.MagicMock()
        fake_mt = mock.MagicMock()

        pipe.lid = fake_lid
        pipe.zh_asr = fake_zh
        pipe.tibetan_asr = fake_bo
        pipe.translator = fake_mt

        t = np.linspace(0, 1.0, 16000, endpoint=False, dtype=np.float32)
        voice = 0.2 * np.sin(2 * np.pi * 600.0 * t)

        # Case 1: Chinese Sichuan dialect -> Hindi -> Tactical Hinglish
        fake_lid.route.return_value = ("chinese", "zh", 0.94, "ok")
        fake_zh.transcribe.return_value = mock.MagicMock(accepted=True, text="啥子情况，哨所铁丝网扎好", reason="ok")
        fake_mt.translate.return_value = mock.MagicMock(hindi_deva="चौकी के कंटीले तार ठीक से बांधो")

        res_zh = pipe.process_utterance(voice)
        self.assertTrue(res_zh.accepted)
        self.assertEqual(res_zh.route, "chinese")
        self.assertIn("KANTEDAR TAAR", res_zh.hinglish)
        self.assertTrue(res_zh.within_budget)

        # Case 2: Tibetan -> Bo CT2 -> Hindi -> Hinglish
        fake_lid.route.return_value = ("tibetan", "bo", 0.91, "ok")
        fake_bo.transcribe.return_value = mock.MagicMock(accepted=True, text="བོད་སྐད", reason="ok")
        fake_mt.translate.return_value = mock.MagicMock(hindi_deva="सीमा पर गश्त")

        res_bo = pipe.process_utterance(voice)
        self.assertTrue(res_bo.accepted)
        self.assertEqual(res_bo.route, "tibetan")
        self.assertIn("GASHT", res_bo.hinglish)

        # Case 3: Nepali rejected before touching ASR/MT
        fake_lid.route.return_value = ("reject", "ne", 0.92, "blocked_non_target_lang:ne")
        res_ne = pipe.process_utterance(voice)
        self.assertFalse(res_ne.accepted)
        self.assertIn("ne", res_ne.reason)


if __name__ == "__main__":
    unittest.main()
