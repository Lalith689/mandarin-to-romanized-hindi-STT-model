import transformers
import torch

model_dir = "models/qwen2.5-0.5b"
print("[*] Loading Qwen2.5-0.5B-Instruct...")
tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
model = transformers.AutoModelForCausalLM.from_pretrained(
    model_dir
)

messages = [
    {
        "role": "system",
        "content": (
            "You are a military intelligence tactical translator deployed on the Sino-Indian border. "
            "You specialize in Mandarin topolects and regional border dialects (Southwestern Mandarin/Sichuanese, "
            "Yunnanese, Central Plains/Henan/Shaanxi, Lan-Yin). "
            "Using the ongoing conversation context, resolve dialect homophones, slang, and dropped pronouns. "
            "Output ONLY the direct translation in natural, high-visibility Romanised Hindi (Hinglish), uppercase, "
            "without preamble or Chinese text."
        )
    },
    {
        "role": "user",
        "content": (
            "Conversation Context:\n"
            "Speaker A earlier said: 'We are at Outpost 3, drone spotted near the river.'\n\n"
            "New Spoken Dialect Audio from Speaker B (Sichuanese):\n"
            "'你干啥子？快点顶上去，把铁丝网搭好！'\n\n"
            "Romanised Hindi (Hinglish):"
        )
    }
]

prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer([prompt], return_tensors="pt")

print("[*] Generating contextual Romanised Hindi...")
with torch.no_grad():
    outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)

reply = tokenizer.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()
print("\n" + "="*70)
print("QWEN2.5 CONTEXTUAL DIALECT -> ROMANISED HINDI OUTPUT:")
print(reply)
print("="*70)
