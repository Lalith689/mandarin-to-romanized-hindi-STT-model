"""
Offline Neural Translator Module:
Translates Chinese (Mandarin and border dialects) into Romanised Hindi (Hinglish).
Uses CTranslate2 INT8 NLLB-200 with Dialect Normalization and Phonetic Transliteration.
"""

import os
import re
from typing import Dict, Any, Optional
import ctranslate2
import transformers
from src.dialect_normalizer import DialectNormalizer, post_process_tactical_hindi
from src.transliterate import devanagari_to_roman


class MandarinToHindiTranslator:
    def __init__(self, model_dir: str = "models/nllb-ct2-int8", device: str = "cpu"):
        self.model_dir = os.path.abspath(model_dir)
        if not os.path.exists(self.model_dir):
            raise FileNotFoundError(f"Translation model directory not found: {self.model_dir}")

        print(f"[*] Initializing CTranslate2 Translator on {device.upper()} (INT8)...")
        self.translator = ctranslate2.Translator(
            self.model_dir,
            device=device,
            compute_type="int8",
            intra_threads=4
        )

        print("[*] Loading NLLB-200 AutoTokenizer...")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model_dir,
            src_lang="zho_Hans",
            tgt_lang="hin_Deva"
        )

        self.normalizer = DialectNormalizer()
        print("[+] Translation Engine Ready!")

    def translate(self, chinese_text: str, beam_size: int = 1) -> Dict[str, Any]:
        """
        Translates Chinese dialect text to:
        - detected_dialect: Dialect classification
        - devanagari_hindi: Standard Devanagari Hindi
        - romanised_hindi: High-contrast, military-readable Hinglish
        - dialect_elements: List of identified border slang / dialect terms
        """
        if not chinese_text or not chinese_text.strip():
            return {
                "source_chinese": "",
                "normalized_chinese": "",
                "detected_dialect": "Silence / None",
                "devanagari_hindi": "",
                "romanised_hindi": "",
                "dialect_elements": []
            }

        chinese_text = chinese_text.strip()

        # Step 1: Analyze dialect & normalize
        normalized_text, dialect_elements = self.normalizer.analyze_and_normalize(chinese_text)
        dialect_tag = self.normalizer.get_dialect_summary(dialect_elements)

        # Step 2: Tokenize normalized Chinese
        token_ids = self.tokenizer.encode(normalized_text)
        source_tokens = self.tokenizer.convert_ids_to_tokens(token_ids)
        target_prefix = ["hin_Deva"]

        # Step 3: Fast CTranslate2 inference
        results = self.translator.translate_batch(
            [source_tokens],
            target_prefix=[target_prefix],
            beam_size=beam_size,
            max_decoding_length=128
        )

        hypothesis = results[0].hypotheses[0]
        # Skip the language tag token (hypothesis[0] is 'hin_Deva')
        content_tokens = hypothesis[1:] if len(hypothesis) > 1 and hypothesis[0] == 'hin_Deva' else hypothesis
        target_ids = self.tokenizer.convert_tokens_to_ids(content_tokens)
        decoded_raw = self.tokenizer.decode(target_ids)

        devanagari = decoded_raw.strip()

        # Step 4: Transliterate Devanagari to Romanised Hindi (Hinglish)
        romanised = devanagari_to_roman(devanagari)
        tactical_hinglish = post_process_tactical_hindi(romanised, source_chinese=chinese_text)

        return {
            "source_chinese": chinese_text,
            "normalized_chinese": normalized_text,
            "detected_dialect": dialect_tag,
            "devanagari_hindi": devanagari,
            "romanised_hindi": tactical_hinglish,
            "dialect_elements": dialect_elements
        }


if __name__ == "__main__":
    translator = MandarinToHindiTranslator()
    
    test_cases = [
        "我们在三号哨所集合，准备巡逻。",
        "你干啥子？快点顶上去，把铁丝网扎好！",
        "中不中？队长让俺俩在哨所守着，看对面印度兵有没有前推。",
        "咋个办？对面无人机飞过实控线了，赶紧报告！",
        "要得，老子马上去前线地堡集合。"
    ]

    print("\n" + "="*70)
    print("MANDARIN DIALECT TO ROMANISED HINDI TRANSLATION TEST")
    print("="*70)

    for tc in test_cases:
        res = translator.translate(tc)
        print(f"\n[Source Chinese]:     {res['source_chinese']}")
        print(f"[Detected Dialect]:   {res['detected_dialect']}")
        print(f"[Devanagari Hindi]:  {res['devanagari_hindi']}")
        print(f"[Romanised Hindi]:   {res['romanised_hindi'].upper()}")
        print("-" * 70)
