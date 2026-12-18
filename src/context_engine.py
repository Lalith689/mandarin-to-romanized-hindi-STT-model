"""
Context-Aware Conversational Intelligence Engine using Qwen2.5-0.5B-Instruct:
Maintains a rolling conversational memory buffer across multi-turn exchanges.
Resolves Chinese dialect homophones, regional slang, and pro-drop (omitted pronouns/subjects)
using the context of the dialogue, and produces direct, military-clear Romanised Hindi (Hinglish).
"""

import os
import re
import torch
import transformers
from typing import Dict, Any, List, Optional


class ContextAwareDialectEngine:
    def __init__(self, model_dir: str = "models/qwen2.5-0.5b", max_history_turns: int = 6):
        self.model_dir = os.path.abspath(model_dir)
        self.max_history_turns = max_history_turns
        self.conversation_history: List[Dict[str, str]] = []

        print(f"[*] Loading Context-Aware Engine: Qwen2.5-0.5B from {self.model_dir}...")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_dir)
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            torch_dtype=torch.float32
        )
        self.model.eval()
        print("[+] Context-Aware Dialect Engine Ready!")

    def reset_history(self):
        """Clears the conversational context buffer for a new conversation."""
        self.conversation_history = []
        print("[*] Conversational context buffer reset.")

    def add_history_turn(self, speaker: str, chinese_text: str, hinglish: str):
        """Appends a turn to the rolling context buffer."""
        self.conversation_history.append({
            "speaker": speaker,
            "chinese": chinese_text,
            "hinglish": hinglish
        })
        if len(self.conversation_history) > self.max_history_turns:
            self.conversation_history.pop(0)

    def format_context_string(self) -> str:
        """Formats recent dialogue turns into a compact context summary."""
        if not self.conversation_history:
            return "No previous dialogue. This is the start of the conversation."
        
        lines = []
        for i, turn in enumerate(self.conversation_history, 1):
            lines.append(f"Turn {i} [{turn['speaker']}]: \"{turn['chinese']}\" -> ({turn['hinglish']})")
        return "\n".join(lines)

    def process_turn(self, current_chinese: str, speaker_label: str = "Speaker") -> Dict[str, Any]:
        """
        Uses conversation context and Qwen2.5 to disambiguate dialect speech
        and generate direct Romanised Hindi (Hinglish).
        """
        if not current_chinese or not current_chinese.strip():
            return {
                "source_chinese": "",
                "context_used": "",
                "romanised_hindi": "",
                "devanagari_hindi": ""
            }

        current_chinese = current_chinese.strip()
        context_str = self.format_context_string()

        system_instruction = (
            "You are an offline military intelligence tactical translator deployed on the Sino-Indian border. "
            "You have complete mastery of Chinese regional dialects and border topolects: "
            "Southwestern Mandarin (Sichuanese, Yunnanese, Guizhou), Central Plains Mandarin (Henan, Shaanxi), "
            "Northwestern Lan-Yin Mandarin, and PLA field slang.\n"
            "CRITICAL TASK:\n"
            "1. Read the ongoing Conversation Context to understand what the two speakers are discussing.\n"
            "2. Using that context, resolve dialect homophones, regional idioms, and dropped pronouns.\n"
            "3. Translate the current spoken dialect sentence into natural, military-clear ROMANISED HINDI (Hinglish).\n"
            "4. Respond with ONLY two lines in this exact format:\n"
            "HINGLISH: <Your Romanised Hindi translation in uppercase>\n"
            "DEVANAGARI: <Hindi in Devanagari script>"
        )

        user_content = (
            f"Ongoing Conversation Context:\n{context_str}\n\n"
            f"Current Spoken Sentence ({speaker_label}):\n\"{current_chinese}\"\n\n"
            "Translate according to the conversation context:"
        )

        messages = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_content}
        ]

        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer([prompt], return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                temperature=0.1
            )

        raw_output = self.tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()

        # Parse HINGLISH and DEVANAGARI lines
        hinglish_match = re.search(r'HINGLISH:\s*(.+)', raw_output, re.IGNORECASE)
        deva_match = re.search(r'DEVANAGARI:\s*(.+)', raw_output, re.IGNORECASE)

        if hinglish_match:
            hinglish_text = hinglish_match.group(1).strip().split('\n')[0]
        else:
            # Fallback if model omitted prefix
            first_line = raw_output.split('\n')[0].strip()
            hinglish_text = re.sub(r'^[A-Za-z]+:\s*', '', first_line).upper()

        if deva_match:
            deva_text = deva_match.group(1).strip().split('\n')[0]
        else:
            deva_text = ""

        # Update context buffer
        self.add_history_turn(speaker_label, current_chinese, hinglish_text)

        return {
            "source_chinese": current_chinese,
            "context_summary": context_str,
            "romanised_hindi": hinglish_text.upper(),
            "devanagari_hindi": deva_text,
            "raw_output": raw_output
        }


if __name__ == "__main__":
    engine = ContextAwareDialectEngine()

    print("\n" + "="*80)
    print("SIMULATING A 2-PERSON CONVERSATION WITH CONTEXTUAL MEMORY")
    print("="*80)

    # Turn 1: Speaker A sets the scene (Standard / Military Putonghua)
    t1 = engine.process_turn("我们在三号哨所集合，无人机准备巡逻。", speaker_label="Speaker A")
    print(f"\n[Turn 1 - Speaker A]: {t1['source_chinese']}")
    print(f"Context: {t1['context_summary']}")
    print(f"Hinglish Output: >>> {t1['romanised_hindi']} <<<")

    # Turn 2: Speaker B replies in heavy Sichuanese dialect, referring back to the drone and outpost
    t2 = engine.process_turn("你干啥子？快点顶上去，把铁丝网搭好！", speaker_label="Speaker B")
    print(f"\n[Turn 2 - Speaker B (Sichuanese)]: {t2['source_chinese']}")
    print(f"Context: {t2['context_summary']}")
    print(f"Hinglish Output: >>> {t2['romanised_hindi']} <<<")

    # Turn 3: Speaker A follows up in Shaanxi dialect
    t3 = engine.process_turn("中不中，咱俩赶紧守着这哒，别让对面过来。", speaker_label="Speaker A")
    print(f"\n[Turn 3 - Speaker A (Shaanxi)]: {t3['source_chinese']}")
    print(f"Context: {t3['context_summary']}")
    print(f"Hinglish Output: >>> {t3['romanised_hindi']} <<<")
