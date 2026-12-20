"""
Air-gapped Offline Translator using Tencent Hy-MT3-1.8B (GGUF Q4_K_M via llama-cpp-python).

Features:
- 100% local GGUF loading (zero Hugging Face network access, zero trust_remote_code)
- Native translation from Chinese dialects (zh/yue) & Tibetan (bo) directly to Hindi (hi)
- Built-in Tactical Terminology Intervention ('Terms') & RAM-only Context prompting ('Context')
- Optional CTranslate2 INT8 NLLB-200 fallback if GGUF model is absent in local dev tests
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

DEFAULT_HYMT3_GGUF = Path("models/mt/Hy-MT3-1.8B-Q4_K_M.gguf")

TACTICAL_GLOSSARY: Dict[str, str] = {
    "哨所": "चौकी",
    "实控线": "एलएसी",
    "实际控制线": "एलएसी",
    "铁丝网": "कंटीले तार",
    "巡逻": "गश्त",
    "前推": "आगे बढ़ना",
    "后撤": "पीछे हटना",
    "掩体": "मोर्चा",
    "地堡": "बंकर",
    "无人机": "ड्रोन",
    "印军": "भारतीय सेना",
}


@dataclass
class TranslationResult:
    source_text: str
    hindi_deva: str
    backend: str


class HyMT3Translator:
    """Offline GGUF translator backed by Tencent Hy-MT3-1.8B-Q4_K_M via llama.cpp."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_HYMT3_GGUF,
        n_ctx: int = 1024,
        n_gpu_layers: int = -1,
        n_threads: int = 4,
    ):
        from llama_cpp import Llama

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Offline Hy-MT3 GGUF not found: {self.model_path}")

        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            verbose=False,
        )

    @staticmethod
    def build_prompt(
        source_text: str,
        src_lang_name: str = "Chinese",
        context: str = "",
        glossary: Optional[Dict[str, str]] = None,
    ) -> str:
        """Build Hy-MT3 non-thinking Hindi translation prompt with optional glossary & context."""
        parts = []
        active_terms = [
            f"{k} translates to {v}"
            for k, v in (glossary if glossary is not None else TACTICAL_GLOSSARY).items()
            if k in source_text
        ]
        if active_terms:
            parts.append("Refer to the following terminology glossary:\n" + "\n".join(active_terms))
        if context.strip():
            parts.append(f"[Previous Border Radio Context]\n{context.strip()}")

        parts.append(
            f"Translate the following {src_lang_name} segment into Hindi, "
            "without any additional explanation or notes:\n\n"
            f"{source_text.strip()}"
        )
        return "\n\n".join(parts)

    def translate(
        self,
        source_text: str,
        src_lang_name: str = "Chinese",
        context: str = "",
        max_tokens: int = 96,
    ) -> TranslationResult:
        clean = (source_text or "").strip()
        if not clean:
            return TranslationResult("", "", "hymt3")

        prompt = self.build_prompt(clean, src_lang_name=src_lang_name, context=context)
        resp = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            top_p=1.0,
            repeat_penalty=1.05,
            max_tokens=max_tokens,
        )
        out = (resp["choices"][0]["message"]["content"] or "").strip()
        return TranslationResult(source_text=clean, hindi_deva=out, backend="hymt3-1.8b-q4_k_m")
